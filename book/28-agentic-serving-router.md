# SGL-28｜专题｜Agentic Serving 与前缀感知路由：SGLang Router、会话亲和与分支 KV 复用

> **主张（一句话结论）**：多轮工具调用与并行分支扇出（Tree-of-Thought、Best-of-N、Sub-Agent）正在把推理集群从单轮问答改造成高前缀复用的状态型工作流。传统的随机与最短队列负载均衡会把同一会话的连续请求打散到不同节点，让单机 RadixCache 几乎失效；而纯缓存亲和路由在热点共享仓库突发时会把上百条请求压进单台机器，把 TTFT P99 拖崩到 2,740.1 ms。SGLang Router（Rust `sgl-router`）用路由器侧近似基数树配合 `balance_abs_threshold` 与 `balance_rel_threshold` 双阈值动态切道，在 8 节点 Agent 集群中保住 **75.0%** 总前缀命中率（其中 11.2% 由主机 HiCache 在工具停顿后热回拉救回），同时把 TTFT P50 压到 11.3 ms、TTFT P99 控在 62.5 ms（比纯亲和路由低 43.8 倍）。
>
> **阅读地图**：导读先给出 5 条量化结论与配套练习入口；第 1 章剖析多轮工具调用与并行分支流量打穿无状态四层或七层均衡器的根因；第 2 章拆解 Rust `sgl-router` 的近似 Radix 树维护、双阈值动态切道以及 PD 分离模式下的 P 池与 D 池独立选路，并在 2.4 节对比 vLLM 与 llm-d Gateway API EPP 打分器的架构取舍；第 3 章串联单机零拷贝分支 KV 复用、工具停顿期 HiCache 下沉回拉与 LPM 调度联动；第 4 章推导工具停顿期 GPU 保活、HiCache 卸载与全量重算的盈亏平衡公式以及热点倾斜排队模型；第 5 章贴出 `sim_sgl_router.py` 在 8 节点集群上的全部真实运行输出，量化对比四种路由策略与双阈值扫描曲线；第 6 章给出 `sgl-router` 起服模板、热点雪崩与 PD 失衡排障表以及上线核对清单。
>
> **配套代码**：[28-agentic-serving-router](../28-agentic-serving-router)（含 `sim_sgl_router.py`、`test_sgl_router.py` 与 16 个单元测试），以及 [Colab Notebook](../colab/28-agentic-serving-router.ipynb)

## 导读：五条量化结论

1. **无状态负载均衡会白白丢掉超过三成的前缀命中率**：在 8 节点 Agent 集群回放（336 条含热点共享仓、4 路并行扇出与工具停顿的请求）中，Random 与 Shortest-Queue 的总前缀命中率分别只有 41.2% 和 44.3%，TTFT P50 停在 24.9 到 28.5 ms；开启前缀感知路由后，总命中率立刻跃升至 75.0%，TTFT P50 砍半至 11.3 ms。
2. **纯缓存亲和路由在热点突发时会制造 43 倍的尾延迟雪崩**：当 24 个并发编码会话共享同一段 2,048 token 仓库上下文并同时触发 4 路分支扇出时，无队列保护的纯 LPM 路由把单节点峰值队列堆到 118 条（倾斜比 3.43 倍），导致 TTFT P99 飙升至 2,740.1 ms；加入 `balance_abs_threshold = 6` 与 `balance_rel_threshold = 1.35` 双阈值泄洪后，仅需 14.6% 的请求切往最短队列，TTFT P99 立即回落到 62.5 ms。
3. **路由器亲和与 Worker HiCache 形成乘数效应**：工具调用停顿 1.8 到 4.5 秒期间，GPU 显存上的旧会话前缀会被高并发流量按 LRU 挤进主机 DRAM HiCache；当路由器把携带工具返回值的下一轮请求准确送回原节点时，64K 上下文经 PCIe Gen5（42 GiB/s）热回拉仅需 95.2 ms，比全量重算（1,158.4 ms）快 **12.2 倍**。
4. **二次注意力让长上下文的 HiCache 收益随长度超线性扩大**：KV 显存占用随序列长度 $`L`$ 线性增长，而 Transformer 的 Prefill 注意力计算包含 $`O(L^2)`$ 二次项。上下文从 4K 拉长到 64K 时，HiCache 热回拉相对重算的加速比从 6.24 倍放大到 12.16 倍，GPU 保活的盈亏平衡停顿时长也从 5.95 秒延长到 11.58 秒。
5. **分支扇出共享前缀可省七成到八成八的 KV 显存**：当 4 路或 16 路并行分支共享 6,144 token 会话前缀并各自附带 384 token 探索后缀时，单机 Radix 树通过页表零拷贝引用，把 4 路分支的 KV 显存从 1.59 GiB 压到 0.47 GiB（省 70.6%、Prefill 提速 3.40 倍），把 16 路分支的 KV 显存从 6.38 GiB 压到 0.75 GiB（省 88.2%、Prefill 提速 8.50 倍）。

---

## 第 1 章 问题域：多轮工具调用与并行分支击穿无状态均衡器

在 [SGL-08｜原理｜RadixAttention：基数树的匹配、插入、加锁与驱逐](./08-radix-attention.md) 里，单张卡上的前缀复用已经非常成熟；在 [SGL-19｜实战｜集群与 RL rollout：路由、权重同步与长尾](./19-cluster-rl.md) 中，我们也初步碰过集群路由问题。可到了真实生产里的 Agentic Serving（代码助手、深度检索代理、自动化运维编排），流量形态发生了结构性剧变，把只看连接数或 CPU 利用率的传统四层、七层无状态负载均衡彻底打穿。

### 1.1 多轮 Tool Use 的“长前缀 + 间歇停顿”特征

一次典型的编码或检索 Agent 任务会连续触发 8 到 30 轮模型调用。第 1 轮注入 2,000 token 的系统指令与工具 Schema 声明，模型输出一次工具调用（例如运行单元测试或检索代码仓）；外部工具执行耗时 1.5 到 10 秒后，把几百 token 的观察结果追加到对话尾部，发回第 2 轮推理。

从推理引擎的视角看，这种负载有两条反直觉特征：

- **前缀占比极高、每轮增量极小**：到了第 10 轮，整条请求携带 16K 到 32K token 上下文，但真正需要新算的只有末尾刚追加的 300 到 800 token 工具输出，前 95% 以上的 token 与上一轮完全一致。
- **跨轮存在秒级空窗期**：外部工具执行期间，模型服务里没有任何关于该会话的在途请求。在传统 Round-Robin 或 Least-Connections 均衡器眼里，第 $`k+1`$ 轮请求是一条全新无状态 HTTP 连接，有 $`(N-1)/N`$ 的概率被扔给另一台根本没有该会话 KV 缓存的 Worker（8 节点集群中缓存击穿率高达 87.5%）。结果整套集群陷入荒诞循环：8 台机器各自缓存着残缺碎片，每来一轮都把长达数万 token 的历史重算一遍，TTFT 和算力账单双双翻倍。

### 1.2 并行分支扇出（Tree-of-Thought / Best-of-N / Sub-Agent）的瞬时热点冲击

为了提升复杂推理的准确率，现代 Agent 框架广泛采用并发扇出原语：主代理读完 6K token 仓库上下文后，在几毫秒内同时发出 4 路甚至 16 路并行子请求（并行生成候选补丁、并行调用子代理审查不同文件，或在思维树里同时展开多条推理路径）。

这给路由层出了一道左右为难的难题：

- **如果路由层把 4 路分支打散到 4 台机器**：4 台机器在同一时刻重复计算同一份 6K token 公共前缀，既浪费了 3 倍 Prefill 算力，又在集群里存了 4 份一模一样的 KV 副本。
- **如果路由层死板地按缓存亲和把所有共享同一仓库的扇出全塞进 1 台机器**：当 20 个开发者或自动化流水线恰好在高峰期同时针对同一个热门代码仓触发 4 路扇出时，80 条并发请求会在半秒内全部涌向最先缓存该仓库前缀的 Worker 0，Worker 0 的等待队列瞬间拉长到上百条，其余 7 台机器却彻底空转，整个集群的 P99 尾延迟直接崩盘。

> **本章收束**：Agentic Serving 同时存在“跨轮长上下文必须亲和复算最小化”与“热门前缀突发扇出必须迅速泄洪”两种反向拉扯。静态散列、无状态均衡和纯亲和路由各自只照顾了其中一头，必须把前缀树视野和队列差阈值同时放进路由层，这正是下一章 SGLang Router 的核心设计。

---

## 第 2 章 SGLang Router 核心算法与 vLLM llm-d EPP 对照

为了在不拖慢高频短请求转发的前提下解决前缀亲和与负载均衡的冲突，SGLang 团队用 Rust 重写了独立的路由代理层 `sgl-router`（提交 `13e05b5` 位于 `sgl-router/` 目录）。选择 Rust 写代理层看重的是微秒级内存安全并发与极低的 GC 抖动，确保单实例路由进程能扛住每秒数万次前缀树查表而不成为集群入口瓶颈。

![SGLang Router 用近似基数树和双阈值在缓存与负载间切道](assets/28-agentic-serving-router/fig-01.svg)

### 2.1 路由器侧近似基数树（Approximate Radix Tree）

一个最直接的工程疑问是：路由器要怎么知道哪台 Worker 缓存了哪些前缀？最朴素的做法是每次转发前向 8 台 Worker 发一次 RPC 查表，可这会立刻引入额外的网络往返和锁竞争；另一种做法是让所有 Worker 把每一次 KV 分配与驱逐事件实时广播给路由器，但这需要引入独立的消息总线并处理乱序丢包。

SGLang Router 选择了一条零额外网络同步、起步成本最低的路线——**在路由器自身内存中维护一棵近似基数树（Approximate Radix Tree）**：

1. **轻量级多租户树节点**：路由器的影子树只记录文本字符前缀（或按固定步长切分的 token 块），每个节点挂载一个 `tenants` 映射表，记录“有哪些 `worker_id` 曾经处理过这条前缀”以及各自的最近访问时间戳。它不存任何 KV 显存张量，也不跟踪 Worker 内部精确的页表编号。
2. **最长前缀匹配（LPM）与匹配率门槛**：收到新请求后，路由器从根节点向下做最长前缀匹配，找出前缀重合度最高的候选 Worker 及其重合比例 $`\rho = L_{\text{matched}} / L_{\text{prompt}}`$。只有当 $`\rho \ge \text{cache\_threshold}`$（命令行参数 `--cache-threshold`，默认典型值 0.30 到 0.50）时，才认为缓存亲和收益足以覆盖潜在的路由倾斜；低于该阈值直接交由最短队列分配，同时把该前缀注册到被选中的 Worker 名下。
3. **后台周期性近似驱逐（`--eviction-interval-secs`）**：既然路由器不实时监听 Worker 的显存驱逐，影子树难免会逐渐膨胀并残留早已从 Worker GPU 上被 LRU 挤掉的过期条目。`sgl-router` 通过后台定时任务按 `--eviction-interval-secs`（例如 60 秒）与最大树容量上限 `--max-tree-size` 清理最老的租户标注，让影子树大致贴合集群真实热工作集。

### 2.2 双阈值动态切道：`balance_abs_threshold` 与 `balance_rel_threshold`

有了近似基数树之后，最核心的防雪崩机制就是双阈值动态切换算法。路由器实时追踪每台 Worker 当前的在途请求数（running + waiting 计数），在转发每一条请求前先算两个全局标量：集群最忙节点的负载 $`Q_{\max} = \max_i Q_i`$ 与最闲节点的负载 $`Q_{\min} = \min_i Q_i`$。

判定集群进入“队列失衡状态”必须**同时满足**绝对差值阈值与相对倍率阈值两个条件：

$$\text{imbalanced} \iff \left(Q_{\max} - Q_{\min} > \theta_{\text{abs}}\right) \;\land\; \left(Q_{\max} > \theta_{\text{rel}} \cdot \max(1,\; Q_{\min})\right)$$

拆开看这两个条件的互补作用，就能明白为什么少掉任何一个都会在线上踩坑：

- **只靠相对倍率 $`\theta_{\text{rel}}`$ 会误伤低负载亲和**：集群很闲时，Worker 0 上有 2 条同一会话的请求，Worker 1 上有 0 条，此时比值高达 2 倍以上，其实 Worker 0 根本没有排队压力。加入绝对差值 $`\theta_{\text{abs}}`$（例如设为 6 或 32，视单机并发能力而定）后，只要负载差在绝对安全带之内，路由器始终坚定地走缓存亲和车道。
- **只靠绝对差值 $`\theta_{\text{abs}}`$ 会在高并发满载时过早放弃缓存**：当 8 台卡全都在高位运行（比如最忙 64 条、最闲 58 条），绝对差值已经达到 6，但相对倾斜其实只有 1.10 倍，大家都在同一水位线上忙。此时相对倍率 $`\theta_{\text{rel}}`$（典型值 1.20 到 1.50）拦截了误切，避免在全集群高负载时盲目打散缓存、反而用重算把整体吞吐压垮。
- **双条件同时触发即刻切道泄洪**：一旦热门前缀突发把 Worker 0 堆高到远超其他节点（例如 $`Q_{\max} = 18, Q_{\min} = 4`$，差值 14 大于 6 且倍率 4.5 大于 1.35），路由器立即切换至最短队列车道，把超额请求导流到空闲 Worker。更妙的是，一旦空闲 Worker 接手并计算完这份热门前缀，路由器会顺手把它也登记进近似基数树的 `tenants` 表——相当于**在热点突发期自动完成热门前缀的按需副本扩容**，后续流量自然在多台已热机的 Worker 之间平摊。

### 2.3 PD 分离模式下的 P 池与 D 池独立路由

在 [SGL-15｜原理｜PD 分离：prefill 和 decode 拆到两组卡上](./15-pd-disagg.md) 的生产部署中，集群分为 Prefill 实例池（P 池）和 Decode 实例池（D 池）。`sgl-router` 原生支持 `--pd-disaggregation` 模式，把一次请求拆成两次目标截然不同的选路决策：

- **P 池选路以缓存亲和为先**：Prefill 节点承担繁重的计算任务并持有 RadixCache 与 HiCache，因此 P 池继续采用近似基数树 + 双阈值 `cache_aware` 策略，最大化跳过重复 Prefill 与热点热回拉，再经 Mooncake 或 NIXL 把算好的 KV 跨机单向传输给目标 Decode 节点。
- **D 池选路以显存与解码队列均衡为先**：Decode 节点并不需要跨轮重算长 prompt，它的核心瓶颈是活跃并发批大小与 HBM KV 剩余容量。因此 D 池优先采用最短队列或最低 KV 水位策略，避免单台 D 节点因同时承接过多长输出 Agent 会话而触发 retract。
- **跨池协同约束**：当业务频繁使用 4 路并行分支扇出时，若 4 路分支在 P 池命中同一台 Prefill 节点共享前缀算完，但在 D 池被分散到 4 台不同的 Decode 节点，共享前缀 KV 需要经 RDMA 复制 4 份传输；对超长共享前缀（如 32K 以上）且短输出的 Best-of-N 评分任务，有时将同一组分支归并到同一台 D 节点反而能省掉 3/4 的跨机 KV 带宽。

### 2.4 vLLM 的做法：llm-d 与 Gateway API EPP 插件化打分器

在多实例前缀感知路由这一层，vLLM 生态选择了依托 Kubernetes Gateway API Inference Extension（即 EPP，Endpoint Picker）和 llm-d 架构走出另一条工程路线。

![SGLang Router 集中式近似树与 vLLM llm-d EPP 打分器的取舍](assets/28-agentic-serving-router/fig-02.svg)

| 工程维度 | SGLang Router（`sgl-router`） | vLLM + llm-d（Gateway API EPP Scorer） | 工程取舍与适用边界 |
|---|---|---|---|
| 代理形态 | 独立 Rust 轻代理，单二进制直接启动，可无缝接管裸机与容器 Worker 池 | 作为 Envoy / Gateway API 的外部处理器（EPP），深度集成 Kubernetes CRD 与服务发现 | 裸机、Slurm 或轻量容器集群部署 `sgl-router` 门槛极低；重度 K8s 多租户网关体系天然贴合 EPP |
| 前缀缓存视图 | 路由器本地维护近似 Radix 树，无须 Worker 推送事件即可工作 | 支持精确 KV Events 推送（Worker 通过 ZeroMQ 或 NATS 上报块增删事件）叠加近似索引 | 当 Worker 因显存紧张频繁驱逐旧块时，EPP 精确事件推送的视图漂移更小，但运维多出一套事件链路 |
| 均衡与亲和仲裁 | 双阈值（`abs` + `rel`）硬切道：均衡走 LPM，失衡切最短队列 | 连续多插件加权打分（Prefix Cache Scorer + Queue Depth Scorer + KV Utilization Scorer 求和选最高分） | 硬切道参数直观、极端热点泄洪干脆；连续加权打分过渡更平滑，但多组权重系数耦合调参成本偏高 |
| LoRA 与优先级支持 | 原生兼容多实例 PD 分离、服务发现与健康检查 | EPP 内置多 LoRA 适配器亲和、Criticality 优先级抢占与 SLO 感知准入控制 | 多租户混跑几十个 LoRA 适配器且需按业务等级抢占时，EPP 的网关控制面表达能力更强 |

两套方案背后的核心共识完全一致：**传统无状态负载均衡已经无法胜任长上下文 Agent 推理，集群网关必须感知 KV 缓存拓扑并把队列负载作为反压信号。** 差别落在一致性与复杂度的交换点上：SGLang Router 用零外部依赖的 Rust 近似树加双阈值切道换来了极简部署和微秒级转发；vLLM + llm-d 则引入了 K8s EPP 与事件总线，以更高的架构组件数量换取精确块视图与细粒度多租户加权控制。

> **本章收束**：路由器侧近似基数树解决了跨轮会话亲和，双阈值硬切道挡住了热点突发雪崩。但请求精准回到原 Worker 之后，单机内部还得接住两件事——工具停顿数秒后前缀还在不在，以及并行扇出分支能不能零拷贝共用显存，这正是第 3 章的内容。

---

## 第 3 章 分支 KV 复用、HiCache 协同与会话保活

把多实例路由和单机内核拆开看，往往只能看到一半收益。真正把 Agentic Serving 跑顺的，是 `sgl-router`、Worker GPU RadixCache 和 Host DRAM HiCache 三层之间的首尾呼应。

### 3.1 工具停顿期的三段接力：GPU LRU 下沉、路由器亲和回流与 PCIe 热回拉

前面提到，Agent 调用外部数据库查询、代码编译或浏览器抓取时，会话会停顿 2 到 10 秒。如果引擎为了防止停顿期间前缀丢失而把 KV 强行锁死在 GPU HBM（Pinning），高并发下很快就会把 80 GiB 显存全部锁满，正在运行的活跃请求反而无处分配 KV；反之如果彻底放弃缓存任其驱逐，下一轮回流就得把几万 token 从头重算一遍。

SGLang 用 HiCache（见 [SGL-14｜原理｜HiCache：显存、主机内存、远端存储三层 KV 缓存](./14-hicache.md)）配合 `sgl-router` 打通了最经济的中间路径：

![工具停顿期 KV 先下沉到主机 HiCache 再按需热回拉](assets/28-agentic-serving-router/fig-03.svg)

1. **停顿释放锁、允许自然下沉**：第 1 轮解码结束后，Scheduler 立刻调用 `dec_lock_ref` 解除该会话在 GPU Radix 树上的引用锁，绝不占用活跃配额。随后几秒内，如果其他并发请求需要显存，GPU 侧 LRU 把该会话的叶子节点逐出，同时 HiCache 后台写回通道在异步 DMA 流上把 KV 页无缝下沉到容积宽裕的主机 DDR5 内存（单机通常配 512 GiB 到 2 TiB RAM，可存下数十倍于单卡 HBM 的停顿会话）。
2. **路由器影子树锁定原节点**：工具执行 3 秒返回，客户端把完整历史加上新工具观察发给 `sgl-router`。因为路由器的 `--eviction-interval-secs`（通常 60 秒以上）远长于 3 秒停顿，近似基数树依然准确记住原 Worker 持有该前缀，将请求直接路由回这台机器。
3. **Host HiCache 热回拉替代全量重算**：原 Worker 在 GPU RadixCache 上未命中时，顺着同一棵分层基数树穿透查到主机内存 HiCache，立即通过 PCIe Gen5（双向有效传输约 42 GiB/s）把前缀 KV 页批量回拉进 GPU，仅对末尾新增的几百个工具观察 token 执行一次轻量 Prefill。在我们的 8 节点集群仿真中，正是这一路径贡献了 **11.2%** 的额外总前缀命中率。

### 3.2 并行分支共享前缀的零拷贝页表引用

当 Agent 在同一台 Worker 上同时展开 $`B`$ 路并行分支（例如 Tree-of-Thought 的 4 路思考链，或 Best-of-N 的 8 路候选生成）时，SGLang 的两级页表（`req_to_token_pool` 与 `token_to_kv_pool`，见 [SGL-07](./07-memory-pool.md)）与 RadixCache 共同完成了**零拷贝物理共享**：

- 共享前缀对应的物理 KV 页在显存池里只存一份，第 1 条分支完成前缀计算或命中缓存并插树后，其余 $`B-1`$ 条分支在 `match_prefix` 阶段直接拿到完全相同的物理槽位索引数组，写入各自的逻辑页表 `req_to_token[req_slot, :L_prefix]`。
- 每条分支只为自己独有的后缀提示和后续自回归生成的 token 分配新的物理 KV 槽位，并通过 `inc_lock_ref` 把共享前缀路径上的引用计数递增到 $`B`$。
- 在解码阶段，哪怕 $`B`$ 条分支的生成长度各不相同，PagedAttention 内核按每条请求的逻辑页表直接并发读取同一块物理前缀内存，全程零显存拷贝；随着各分支陆续结束，引用计数逐一递减归零，共享前缀才重新恢复可驱逐状态。

### 3.3 LPM 调度策略与缓存感知路由的跨层联动

把 4 路共享前缀的并行分支送到同一台 Worker 后，单机调度器的队列排序策略同样关键。如果单机开的是纯先来先服务（`--schedule-policy fcfs`），而等待队列里恰好插着几条互不相关的长请求，第 1 路分支算完进入解码后，它的共享前缀还没等第 2 到 第 4 路分支进批，就可能在极端内存紧张时被中间插入的无关长请求冲刷掉。

开启默认推荐的 `--schedule-policy lpm`（Longest Prefix Match，最长前缀优先）后，单机调度器每轮组批都会按当前 RadixCache 里的最长前缀命中长度对等待队列重新排序：刚命中前缀的那组并行分支会被自动聚拢到相邻调度步里集中消费完，最大程度缩短共享前缀在缓存中的暴露窗口，把路由器辛辛苦苦聚合起来的亲和度完整兑现成 GPU 吞吐。

> **本章收束**：路由器负责“把同一会话和同一簇分支送回同一张卡”，HiCache 负责“在工具停顿的秒级空窗期用廉价主机内存保住前缀”，单机 Radix 页表与 LPM 调度负责“让并行分支零拷贝共享并集中消费”。下一章我们把这套协同关系写成精确的量化模型，算清每一笔收益与拐点。

---

## 第 4 章 量化模型：工具停顿盈亏平衡与热点倾斜排队分析

线上调参最怕拍脑袋。这一章给出两套可直接代入业务参数反推配置的数学模型：第一套决定工具停顿期间该选 GPU 保活、HiCache 卸载还是直接重算；第二套刻画热点倾斜下双阈值切道的排队稳态边界。

### 4.1 工具停顿期三策略盈亏平衡公式

假设一条 Agent 会话携带上下文长度 $`L`$（单位：token），单 token 的 KV 显存占用为 $`b_{\text{kv}}`$（例如 Qwen3.8-27B FP8 全注意力部分为 64 KiB/tok），整条会话的 KV 体积为 $`V(L) = L \cdot b_{\text{kv}}`$。设外部工具停顿时长为 $`t_{\text{pause}}`$，单卡可用 KV 池总容量为 $`M_{\text{pool}}`$（例如 40 GiB），PCIe Gen5 主机到 GPU 有效带宽为 $`B_{\text{pcie}}`$（实测约 42 GiB/s）。

首先写清恢复前缀的两种耗时——**全量重算耗时**包含线性投影与二次注意力项，而 **HiCache 热回拉耗时**严格与 KV 体积成线性正比：

$$T_{\text{recompute}}(L) = c_1 \left(\frac{L}{1000}\right) + c_2 \left(\frac{L}{1000}\right)^2, \qquad T_{\text{pull}}(L) = \frac{V(L)}{B_{\text{pcie}}}$$

再看 GPU 强行保活（Pinning）的机会成本：在停顿的 $`t_{\text{pause}}`$ 秒内，锁住 $`V(L)`$ 显存等价于让集群持续损失比例为 $`\phi(L) = V(L) / M_{\text{pool}}`$ 的有效并发吞吐能力。令锁显存损失的等效计算时间与省下的重算时间相等，得到 GPU 保活相对重算的盈亏平衡停顿时长 $`t_{\text{break}}(L)`$（乘上负载压力系数 $`\eta`$）：

$$t_{\text{break}}(L) = \frac{T_{\text{recompute}}(L)}{\eta \cdot \phi(L)} = \frac{M_{\text{pool}} \cdot T_{\text{recompute}}(L)}{\eta \cdot L \cdot b_{\text{kv}}}$$

把这个公式画成曲线（代入 $`c_1 = 8.5\text{ ms/1K}`$、$`c_2 = 0.14\text{ ms/(1K)}^2`$、$`b_{\text{kv}} = 64\text{ KiB/tok}`$、$`M_{\text{pool}} = 40\text{ GiB}`$、$`B_{\text{pcie}} = 42\text{ GiB/s}`$、$`\eta = 1.0`$），结果非常清晰：

![上下文拉长到 64K 时 HiCache 热回拉比重算快 12.2 倍](assets/28-agentic-serving-router/fig-04.svg)

| 会话上下文长度 $`L`$ | KV 体积 $`V(L)`$ | 全量重算耗时 | HiCache 热回拉耗时 | HiCache 相对加速比 | GPU 保活盈亏拐点 $`t_{\text{break}}`$ | 5 秒工具停顿推荐策略 |
|---|---|---|---|---|---|---|
| 4,096 | 0.25 GiB | 37.2 ms | 6.0 ms | 6.24 倍 | 5.95 s | HiCache 主机卸载 |
| 8,192 | 0.50 GiB | 79.0 ms | 11.9 ms | 6.64 倍 | 6.32 s | HiCache 主机卸载 |
| 16,384 | 1.00 GiB | 176.8 ms | 23.8 ms | 7.43 倍 | 7.07 s | HiCache 主机卸载 |
| 32,768 | 2.00 GiB | 428.9 ms | 47.6 ms | 9.01 倍 | 8.58 s | HiCache 主机卸载 |
| 65,536 | 4.00 GiB | 1,158.4 ms | 95.2 ms | 12.16 倍 | 11.58 s | HiCache 主机卸载 |

从表里可以提炼出三条直接可执行的判据：

1. **只要停顿超过 2 秒，绝不锁死 GPU 显存**：即使在 64K 超长上下文下，GPU 强保活的理论拐点也只有 11.58 秒，且高并发下压力系数 $`\eta > 2`$ 会把拐点再砍半；把锁放开、让主机 HiCache 接盘，既零 GPU 容量浪费，又能在回归时拿到 6.2 到 12.2 倍的恢复加速。
2. **上下文越长，开启 HiCache 的 ROI 越陡峭**：在 4K 短对话上，重算与回拉只差 31.2 ms；到了 64K 编码代理会话，二次注意力把重算拉到 1.16 秒，HiCache 回拉只要 95.2 ms，单轮直接省下超过 **1 秒**的 TTFT。
3. **PCIe 带宽退化会直接削弱回拉优势**：如果宿主机跑在 PCIe Gen3 x16（有效带宽约 12 GiB/s）而非 Gen5（42 GiB/s），64K 热回拉耗时会从 95.2 ms 涨到约 333 ms，加速比缩水至 3.5 倍但依然明显快于重算；若进一步落盘到慢速 NVMe 或高延迟远端存储，就必须按实测带宽重算 $`T_{\text{pull}}(L)`$ 是否低于 $`T_{\text{recompute}}(L)`$。

### 4.2 热点倾斜系数与双阈值切道的排队论边界

设集群有 $`N`$ 台同构 Worker，总到达率为 $`\lambda`$，单节点命中缓存后的等效服务率为 $`\mu_{\text{hit}}`$，未命中全量重算的服务率为 $`\mu_{\text{miss}}`$（显然 $`\mu_{\text{hit}} > \mu_{\text{miss}}`$）。若热点会话把比例为 $`p_{\text{hot}}`$ 的并发请求集中砸向某 1 台持有该前缀的节点，该热点节点的实际到达率为：

$$\lambda_{\text{hot}} = \left(p_{\text{hot}} + \frac{1 - p_{\text{hot}}}{N}\right) \lambda$$

在无负载保护的纯缓存亲和路由下，只要出现局部突发导致热点节点利用率 $`\rho_{\text{hot}} = \lambda_{\text{hot}} / \mu_{\text{hit}} \ge 1`$，哪怕全集群平均利用率还不到 40%，根据 M/G/1 排队理论，热点节点的队列长度和等待延迟都会发散飙升——这就是为什么下一章仿真里 Pure Cache-Aware 的平均缓存命中率最高（79.0%），P99 却炸到了 2.74 秒。

双阈值切道机制相当于给热点节点的在途队列加上了一道软上限 $`Q_{\text{cap}} \approx \max(Q_{\min} + \theta_{\text{abs}},\; \theta_{\text{rel}} \cdot Q_{\min})`$：一旦热点队列触顶，超出的到达率 $`\Delta \lambda = \lambda_{\text{hot}} - \mu_{\text{hit}}`$ 被立即导流给最闲的 $`k`$ 台备用节点。虽然备用节点首次接手时要按 $`\mu_{\text{miss}}`$ 支付一次冷启动重算代价，但算完后立刻晋升为该热门前缀的新副本节点，使热点承载力瞬间翻倍至 $`(k+1)\mu_{\text{hit}}`$。因此阈值选定的黄金准则是：**让 $`\theta_{\text{abs}}`$ 足够小以防止单节点排队超过 SLO 预算，同时足够大以避免对正常单会话 4 路小扇出产生不必要的过早拆散**。

> **本章收束**：工具停顿模型证明“不锁 GPU + Host HiCache 热回拉”在 4K 到 64K 全区间主导胜出，排队模型解释了双阈值切道为何能在牺牲极小命中率的前提下根治热点尾延迟。接下来直接看离线模拟器跑出来的真实数字。

---

## 第 5 章 离线 CPU 模拟器实算：8 节点集群策略对比与分支复用

本章配套代码 `28-agentic-serving-router/sim_sgl_router.py` 用纯 Python 标准库搭建了完整的 8 节点 Agentic 集群仿真环境：每个节点独立运行两级前缀缓存（GPU 24K + Host HiCache 256K，链式哈希防跨前缀碰撞）与排队争用模型，前端由 `ApproxRadixTree` 与四种路由策略驱动。以下全部表格均为 `python3 sim_sgl_router.py --scenario all` 的真实标准输出。

### 5.1 场景一：四种路由策略在 8 节点 Agent 集群上的横向对比

工作负载共生成 336 条请求：包含 24 个在 400 ms 窗口内爆发、共享 2,048 token 热点代码仓前缀并触发 4 路并行分支扇出的热会话，叠加 48 个带 1.8 到 4.5 秒外部工具停顿的后台多轮会话。

```text
=== Scenario 1: 8-Worker Agentic Cluster Routing Policy Comparison ===
Policy                         |  GPU Hit |  HiCache | Total Hit |  TTFT p50 |  TTFT p95 |  TTFT p99 |  Imbal | PeakQ
---------------------------------------------------------------------------------------------------------------------
Random (Stateless)             |    36.9% |     4.3% |     41.2% |    28.5ms |    83.9ms |   204.3ms |  1.17x |    28
Shortest-Queue (Least-Load)    |    39.0% |     5.3% |     44.3% |    24.9ms |    45.1ms |    64.4ms |  1.02x |    16
Pure Cache-Aware (LPM Only)    |    74.9% |     4.1% |     79.0% |    21.2ms |  2464.3ms |  2740.1ms |  3.43x |   118
SGLang Dual-Threshold Radix    |    63.8% |    11.2% |     75.0% |    11.3ms |    41.0ms |    62.5ms |  1.36x |    21
```

![双阈值路由保住 75% 命中率并把 P99 从 2740 ms 压到 62.5 ms](assets/28-agentic-serving-router/fig-05.svg)

四行对照把每种路由策略的真实面目照得清清楚楚：

- **Random 与 Shortest-Queue**：队列极其均匀（Shortest-Queue 倾斜比仅 1.02 倍，峰值队列 16），可由于完全不懂前缀拓扑，总命中率被钉死在 41.2% 到 44.3%，连 Host HiCache 也几乎帮不上忙（仅 4.3% 到 5.3%），导致大量重复 Prefill，TTFT P50 卡在 24.9 到 28.5 ms。
- **Pure Cache-Aware（纯亲和 LPM）**：表面看总命中率最高（79.0%），却在热点共享仓与 4 路扇出爆发时彻底沦陷——单台热点节点被硬塞进 **118 条**并发队列（倾斜比 **3.43 倍**），不仅把 P95 和 P99 推上 **2,464.3 ms** 和 **2,740.1 ms** 的灾难水位，连中位 TTFT（21.2 ms）都被拥堵拖慢到不如双阈值方案。
- **SGLang Dual-Threshold Radix**：全维度胜出。总前缀命中率稳在 **75.0%**（只比纯亲和少 4 个百分点），其中 **11.2%** 由 HiCache 在工具停顿后精准热回拉救回；中位 TTFT 砍半到 **11.3 ms**（比 Shortest-Queue 快 2.2 倍），P95 压到 **41.0 ms**，P99 稳稳守在 **62.5 ms**——既比纯亲和低 43.8 倍，还略优于牺牲了缓存命中率的 Shortest-Queue（64.4 ms）。

### 5.2 场景二：双阈值参数扫描（`balance_abs_threshold` 与 `balance_rel_threshold`）

为了看清切道灵敏度怎样影响命中率与尾延迟，运行 `python3 sim_sgl_router.py --scenario threshold`，在同一份 Agent 流量上扫描五档阈值组合：

```text
=== Scenario 2: Dual-Threshold Sweep (abs_threshold, rel_threshold) ===
Threshold Setting                | Total Hit | LB Fallbk |  TTFT p50 |  TTFT p95 |  TTFT p99 |  Imbal
-----------------------------------------------------------------------------------------------------
Strict LB (abs=2, rel=1.10)      |     63.9% |     47.6% |    20.8ms |    40.8ms |    61.6ms |  1.21x
Tight LB (abs=4, rel=1.20)       |     73.2% |     20.2% |    11.5ms |    37.1ms |    53.7ms |  1.26x
Balanced (abs=6, rel=1.35)       |     75.0% |     14.6% |    11.3ms |    41.0ms |    62.5ms |  1.36x
Cache-First (abs=16, rel=1.60)   |     72.5% |     19.0% |    14.7ms |    43.8ms |    71.3ms |  1.19x
No LB Guard (abs=999, rel=99)    |     79.0% |      0.0% |    21.2ms |  2464.3ms |  2740.1ms |  3.43x
```

这张扫描表揭示了一个非常实用的 U 形甜点区间：

- **过严切道（`abs=2, rel=1.10`）**：将近一半请求（47.6%）被强制切去最短队列，总命中率滑落到 63.9%，TTFT P50 反弹至 20.8 ms。
- **最佳甜点带（`abs=4..6, rel=1.20..1.35`）**：仅用 14.6% 到 20.2% 的泄洪比例，就同时锁定了最高区间命中率（73.2% 到 75.0%）、最低 P50（11.3 到 11.5 ms）和最低 P99（53.7 到 62.5 ms）。其中 `Tight LB (abs=4, rel=1.20)` 在本次负载下更是压出了全局最低的 **53.7 ms** P99。
- **过松放任（`abs=16` 以上直至关闭保护）**：放任热点先积压成大队列后再延迟泄洪，不仅 P99 回升到 71.3 ms，甚至因为热点节点单机 GPU 池被冲刷过度导致总命中率反而略降（72.5%）；彻底取消保护后 P99 立刻失控飙升至 2,740.1 ms。

### 5.3 场景三：并行分支零拷贝 KV 共享量化收益

运行 `python3 sim_sgl_router.py --scenario branch`，计算共享前缀 6,144 token、每分支独有后缀 384 token（64 KiB/tok）下，从 1 路到 16 路并行分支扇出的显存与 Prefill 耗时对比：

```text
=== Scenario 3: Parallel Branch KV Sharing (Prefix=6144, Suffix=384, 64 KiB/tok) ===
Branches |  Naive KV | Shared KV |  KV Saved | Naive Prefill | Shared Prefill |  Speedup
----------------------------------------------------------------------------------------
       1 |    0.40 G |    0.40 G |      0.0% |        62.0ms |         62.0ms |    1.00x
       2 |    0.80 G |    0.42 G |     47.1% |       124.0ms |         65.7ms |    1.89x
       4 |    1.59 G |    0.47 G |     70.6% |       248.1ms |         73.0ms |    3.40x
       8 |    3.19 G |    0.56 G |     82.4% |       496.1ms |         87.6ms |    5.67x
      16 |    6.38 G |    0.75 G |     88.2% |       992.3ms |        116.7ms |    8.50x
```

![4 路到 16 路并行分支共享前缀可省 71% 到 88% 的 KV 显存](assets/28-agentic-serving-router/fig-06.svg)

结果一目了然：当 Best-of-N 或多路径代码生成把扇出开到 8 路时，如果无状态网关把这 8 条分支打散到 8 台不同 Worker，集群一共消耗 3.19 GiB KV 显存和 496.1 ms 等效单卡 Prefill 计算时间；经 `sgl-router` 聚合到同一台 Worker 并走 Radix 页表零拷贝共享后，整组 8 路分支只占 **0.56 GiB** KV（节省 **82.4%**），总 Prefill 耗时压到 **87.6 ms**（加速 **5.67 倍**）。

> **本章收束**：真实仿真输出用无可辩驳的数字坐实了整篇主线——`sgl-router` 的双阈值近似基数树是 Agentic Serving 的默认必选项，且阈值必须落在“既能拦住热点雪崩、又不打碎正常多轮与 4 路扇出”的甜点区间里。最后一章直接给可抄走的生产命令与排障手册。

---

## 第 6 章 调参、排障与上线核对清单

### 6.1 SGLang Router 生产起步命令

下面给出两套标准起步命令：一套用于传统混合部署（8 台同构 Worker 均开启 HiCache 与 LPM 调度），另一套用于大规模 PD 分离集群。

**模式一：8 节点同构 Agent 集群（缓存感知 + 双阈值 + Host HiCache）**

```bash
# 1. 每台 Worker 开启 HiCache 主机卸载与最长前缀优先调度
sglang serve \
  --model-path Qwen/Qwen3.8-27B-FP8 \
  --enable-hierarchical-cache \
  --hicache-ratio 2.0 \
  --schedule-policy lpm \
  --host 0.0.0.0 --port 30001

# 2. 启动 Rust sgl-router 接管 8 台 Worker
python3 -m sglang_router.launch_router \
  --worker-urls http://worker-0:30001 http://worker-1:30001 \
                http://worker-2:30001 http://worker-3:30001 \
                http://worker-4:30001 http://worker-5:30001 \
                http://worker-6:30001 http://worker-7:30001 \
  --policy cache_aware \
  --cache-threshold 0.30 \
  --balance-abs-threshold 16 \
  --balance-rel-threshold 1.35 \
  --eviction-interval-secs 60 \
  --max-tree-size 16777216 \
  --host 0.0.0.0 --port 8000
```

**模式二：PD 分离集群（P 池缓存亲和 + D 池最短队列）**

```bash
python3 -m sglang_router.launch_router \
  --pd-disaggregation \
  --prefill http://p-0:30001 http://p-1:30001 http://p-2:30001 http://p-3:30001 \
  --decode  http://d-0:30002 http://d-1:30002 http://d-2:30002 http://d-3:30002 \
  --policy cache_aware \
  --cache-threshold 0.35 \
  --balance-abs-threshold 12 \
  --balance-rel-threshold 1.30 \
  --eviction-interval-secs 60 \
  --host 0.0.0.0 --port 8000
```

五个关键路由参数的调优口诀：

1. **`--policy cache_aware`**：Agentic 多轮与分支场景的必选策略，开启近似 Radix 树与双阈值仲裁。
2. **`--cache-threshold`（起步 0.30）**：控制多高的前缀重合度才值得触发亲和路由。系统提示极短而用户对话极长时适当调高到 0.45，避免仅因共用 200 token 系统提示就把互不相干的会话硬绑到同一台机器。
3. **`--balance-abs-threshold`（起步 12 到 32，按单机并发上限的 15% 到 25% 设定）**：单机能扛 128 并发时可设 16 到 32；长上下文高显存模型单机仅扛 24 并发时必须压低到 4 到 8，切忌照搬大并发默认值导致单机队列先爆再泄洪。
4. **`--balance-rel-threshold`（起步 1.30 到 1.50）**：高吞吐热点突发场景往 1.20 到 1.30 收紧，优先保 P99；低并发重前缀场景放宽到 1.50，多保缓存命中。
5. **`--eviction-interval-secs`（起步 60 秒）与 `--max-tree-size`**：周期略长于业务最长工具调用停顿时间（例如工具最大等待 30 秒则设 60 到 120 秒），但不要拉长到几小时，防止路由器影子树过度漂移指向早已失活的冷节点。

### 6.2 高频线上故障排障表

| 线上现象 | 优先排查指标与日志 | 根因判断 | 处置动作 |
|---|---|---|---|
| 单台 Worker 队列积压上百条、TTFT P99 飙升数秒，其余节点空闲 | 核对路由器各 Worker QPS 分布与 `lb_fallback` 切道比例 | `--balance-abs-threshold` 或 `--balance-rel-threshold` 设得过高，热点共享前缀突发未能触发泄洪 | 按单机安全并发上限的 15% 下调 `--balance-abs-threshold`，并将 `--balance-rel-threshold` 收紧至 1.25 到 1.35 |
| 路由器日志显示前缀命中率超 70%，但 Worker 侧真实 `cache_hit_rate` 不到 25% | 对比 `sgl-router` 影子树命中与 Worker Prometheus 真实 KV 命中指标 | 影子树漂移：Worker 显存池过小导致前缀在几秒内已被 GPU 驱逐，或工具停顿超长而未开 HiCache | 在 Worker 启用 `--enable-hierarchical-cache` 扩大有效前缀存活时间，同时缩短 `--eviction-interval-secs` 并限制 `--max-tree-size` |
| 4 路并行分支几乎同时发到网关，却全部落到 4 台不同 Worker 各自重算 | 检查客户端是否先发一次公共前缀预热，或同时发出 4 条冷请求触发竞态 | 4 条冷请求在第 1 条插树前同时抵达路由器，影子树尚未登记任何 Worker，全部走了最短队列打散 | 业务侧对大前缀扇出采用“主线程先发 1 步短规划预热前缀，随后并发 4 路子分支”，或将公共 `session_id` 一致性路由作为冷启前导 |
| 多轮工具调用每轮都回原节点，但每次恢复仍要花数百毫秒 | 排查 Worker 侧 `hicache_hit_rate` 与宿主机 PCIe 链路协商速率 | 未开 HiCache 导致停顿期被 GPU 驱逐后全量重算；或宿主 PCIe 降速至 Gen3 拖慢热回拉 | 开启 `--enable-hierarchical-cache` 并确保主机预留充足 pinned RAM；用 `nvidia-smi topo -m` 与 PCIe 带宽工具复核 H2D 链路速率 |
| PD 分离集群中 P 池命中率正常，但端到端延迟抖动且 D 池频繁 retract | 核对 P 池与 D 池各自队列长度、KV 水位与 RDMA 传输耗时 | D 池误用了缓存亲和导致长输出会话集中压垮单台 Decode 节点，或 P/D 实例配比失衡 | 确保 D 池走最短队列或最低 KV 水位选路；按实际输入输出长度比重新核算 P/D 节点数量配比（见 [SGL-15](./15-pd-disagg.md)） |

### 6.3 上线前核对清单

- **路由策略核对**：确认生产入口启用 `--policy cache_aware`，禁止在多轮 Agent 集群前端直接裸挂 Round-Robin 四层均衡器。
- **双阈值匹配单机水位**：把 `--balance-abs-threshold` 锚定在单机目标并发的 15% 到 25%，并在压测环境注入“20 并发共享热门前缀 + 4 路扇出”突刺，确认 `TTFT P99` 曲线平滑无尖峰。
- **影子树与真实命中对账**：监控面板同时摆出 `sgl-router` 预测命中率与 Worker 真实 KV 命中率（含 HiCache 命中率），两者差值长期超过 15 个百分点立即排查驱逐周期与主机内存水位。
- **工具停顿期保活验证**：用真实 3 到 10 秒停顿间隔回放多轮 Tool Use，验证 Worker 开启 HiCache 且无人工 GPU 显存锁死，观测 Host DRAM 热回拉占比。
- **并行扇出冷启防打散**：对于 8K 以上长前缀的多路分支任务，在编排层保证前缀首轮落盘后再并发扇出，并在 Worker 侧锁定 `--schedule-policy lpm`。

### 6.4 诚实清单与参考文献

- **仿真模型与真实线上差异声明**：第 4 章的盈亏平衡曲线与第 5 章的 8 节点集群指标均来自 `28-agentic-serving-router/sim_sgl_router.py` 的离散事件离线仿真。仿真用确定性时延模型刻画了队列争用、GPU LRU 驱逐、HiCache 热回拉与热点倾斜的定性与定量关系，未涵盖网络抖动、跨 NUMA 内存访问及非均匀输出长度方差；生产上线前须以自有 Agent 流量回放复测阈值。
- **影子树近似性边界**：`sgl-router` 近似基数树不感知 Worker 内部由多租户并发引发的瞬时显存回收，当集群面临极高频随机短请求混跑长 Agent 会话导致 GPU 缓存寿命短于数秒时，建议同时开启 Worker HiCache 或评估具备 KV 事件上报能力的网关架构。

**参考文献**

- [[1]](https://www.lmsys.org/blog/2024-12-04-sglang-v0-4/) LMSYS Blog — SGLang v0.4: Zero-Overhead Batch Scheduler, Cache-Aware Load Balancer (2024-12-04)
- [[2]](https://github.com/sgl-project/sglang/tree/13e05b5/sgl-router) SGLang 源码（提交 `13e05b5`）— `sgl-router/`（Rust `sgl-router` 近似基数树、双阈值路由与 PD 分离转发）
- [[3]](https://www.lmsys.org/blog/2025-09-10-sglang-hicache/) LMSYS Blog — SGLang HiCache: Fast Hierarchical KV Caching (2025-09-10)
- [[4]](https://arxiv.org/abs/2407.00023) Srivatsa V, et al. Preble: Efficient Distributed Prompt Scheduling for LLM Serving. arXiv (2024)
- [[5]](https://gateway-api-inference-extension.sigs.k8s.io/) Kubernetes SIG Network — Gateway API Inference Extension（EPP Endpoint Picker 与插件化打分器）
- [[6]](https://github.com/llm-d/llm-d) llm-d Project — Kubernetes-Native Distributed Inference Serving for vLLM

---

[在 Colab 里跑本章 CPU 练习](https://colab.research.google.com/github/zyaochen/zero-to-sglang/blob/main/colab/28-agentic-serving-router.ipynb) · [上一章](./27-multimodal-vlm.md) · [目录](./README.md) · [下一章](./29-determinism-alignment-benchmark.md)
