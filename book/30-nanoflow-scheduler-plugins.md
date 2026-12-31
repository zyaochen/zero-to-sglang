# SGL-30｜前沿｜片内异构流水线 NanoFlow、调度预算与插件化扩展：从 PrefillAdder 到 TVM FFI

> **主张（一句话结论）**：把单机多卡推理引擎从「能跑通」推进到「逼近理论算力上限且可扩展到任意新硬件」，绕不开三道深水区工程关：第一，在调度层看清 `PrefillAdder` 只保 KV 显存不保 GPU 算力份额的真实语义，靠四重预算、批内前缀去重与 `PrefillDelayer` 守住吞吐和 CUDA Graph 稳态；第二，打破「算完一层 GEMM、再算注意力、再等通信」的串行节拍，用片内异构流水线 NanoFlow（配合 MoE 侧 TBO、SBO、DeepEP、EPLB 与 Context Parallel Zigzag）把计算、HBM 访存与网络通信三条异构资源同时压满；第三，用 TVM FFI 统一跨框架算子 ABI 与流透传，用 Python `entry_points` 延迟门控机制把新硬件平台和定制插件零侵入地接进 SGLang 主干。
>
> **阅读地图**：导读先给五条量化结论；第 1 章深入 SGLang 调度策略谱系、批内前缀去重、`PrefillAdder` 四重预算状态机与跨 DP `PrefillDelayer` 同步机制；第 2 章完整推导 NanoFlow 全局三元代价模型、两阶段 MILP 搜索、SM 配额干扰与消融账本，并说明低并发与访存受限边界；第 3 章拆解大规模 MoE 与超长上下文的四组核心并行原语（TBO 批量拐点、SBO 单批内钩子、DeepEP 双模与 EPLB 贪心副本均衡、Context Parallel Zigzag 与全局 LSE 合并），并在 3.4 节对比 vLLM 的实现取舍；第 4 章剖析 TVM FFI 符号绑定与 SGLang 三组 `entry_points` 延迟发现架构；第 5 章贴出 `sim_nanoflow_scheduler.py` 全部真实运行输出；第 6 章给出生产调参模板、排障速查表与上线核对清单。
>
> **配套代码**：[30-nanoflow-scheduler-plugins](../30-nanoflow-scheduler-plugins)（含 `sim_nanoflow_scheduler.py`、`test_sgl30.py` 与 9 个单元测试），以及 [Colab Notebook](../colab/30-nanoflow-scheduler-plugins.ipynb)

## 导读：五条量化结论

1. **批内前缀去重可把并发共享长前缀的 Prefill 算力砍掉四成到六成**：4 条同时到达、尚未写入基数树的请求若共享 2,400 token 前缀加 1,650 token 后缀，常规执行会重复计算 4 遍前缀；利用 `temporary_deprioritized` 先跑首条写树再释放其余 3 条命中缓存，直接省下 **44.4%** 算力（在 4,096 共享前缀加 1,024 后缀下更达 **60.0%**）。
2. **NanoFlow 的增益严格来自异构资源重叠而非切分本身**：在 8 卡 H100 跑 LLaMA-2 70B（$`B_{\text{dense}} = 2048`$）下，串行执行让 Tensor Core 在 Decode Attention 与 TP 通信期间空转约 60%；消融账本显示，只做 Nano-Batch 切分而不重叠吞吐反而**倒退 13.2%**（小分块削弱 GEMM 效率），叠加网络重叠转正至 1.07 倍，再叠加访存重叠升至 1.17 倍，端到端最高触达理论算力上限的 **68.5%**（相对传统基线提速 1.91 到 4.18 倍）。
3. **TBO Decode 存在 64 到 128 tok/GPU 的硬拐点**：MoE 双批重叠（TBO）在 Prefill 阶段可把单批容量从 8K 翻倍到 16K 并带来 27% 到 40.5% 的吞吐提升；但在 Decode 阶段，每卡仅 32 token 时强行拆双批会令吞吐**暴跌 27.0%**，只有跨过 64 到 128 tok/GPU 拐点后才转为正收益（256 tok/GPU 时达 **+25.5%**），低批量必须改用单批内重叠 SBO。
4. **EPLB 贪心副本与 Zigzag 配对把倾斜直接拉平**：8 专家极度热点分布加入 4 个冗余副本后，贪心挑 `argmax(w_e / r_e)` 放置把均衡度（均值除最大值）从 0.327 翻倍拉到 **0.655**、最热单槽负载从 420 压到 140；32K 序列在 8 卡 Prefill Context Parallel 下，朴素连续切分导致 1.87 倍因果计算倾斜，改用 `2 × CP` 首尾 Zigzag 配对后倾斜度精准降为 **1.00 倍**，Decode 侧全局 `logsumexp` 合并相对全量注意力的最大绝对误差仅 `2.776e-17`。
5. **插件延迟发现与符号流校验消掉跨硬件接入隐患**：TVM FFI 通过 `TVMFFIEnvGetStream` 透传 PyTorch 当前 CUDA Stream 与 `TensorMatcher` 入口符号断言，堵住 CUDA Graph 回放流错位与越界隐患；SGLang 三组 `entry_points` 依赖 `pip install -e .` 元数据而非 `PYTHONPATH`，配合环境变量白名单与 `importlib.util.find_spec` 实现零提前导入与零无关 GPU 初始化。

---

## 第 1 章 调度器深水区：策略谱系、`PrefillAdder` 四重预算与 `PrefillDelayer`

在 SGL-05 和 SGL-06 里我们建立了调度循环和 Chunked Prefill 的基础心智模型。真正要读懂主干 `schedule_policy.py` 与 `scheduler.py` 在高并发混合负载下的边界行为，必须把调度策略的退化条件、`PrefillAdder` 的四重扣减状态机以及跨 DP 注意力同步看透。

![PrefillAdder 先锁前缀再扣四重预算，批内去重可省四成以上算力](assets/30-nanoflow-scheduler-plugins/fig-01.svg)

### 1.1 调度策略谱系、HRRN 防饥饿与批内前缀去重

SGLang 的 `SchedulePolicy` 把等待队列排序清晰划成两大家族：
- **缓存感知家族（CacheAware）**：包含最长前缀优先 `LPM`、按子树权重深度遍历 `DFS_WEIGHT`、最高响应比优先 `HRRN` 以及最短未缓存预填充优先 `SHORTEST_PREFILL_FIRST`（配 `shortest_prefill_chunk_limit` 限制单次切块上限）。其中 `HRRN` 专治长请求在 `LPM` 或短任务优先下被无限饿死的问题，其响应比定义为：

$$
R = 1 + \frac{W}{\max(1,\; U)}, \qquad W = \text{processed\_tokens} - \text{arrival\_snapshot}
$$

其中 $`W`$ 是该请求自到达以来全系统累计已处理的 token 推进量，$`U`$ 是该请求自身剩余未命中前缀的待算长度。随着系统推进，等待已久的长请求 $`W`$ 持续增长，最终必定反超新来的短请求获得调度权。
- **缓存无关家族（CacheAgnostic）**：包含 `FCFS`、`LOF`（最长输出优先）、`RANDOM` 与 `ROUTING_KEY`。此外有一条极关键的工程保护阈值：**当等待队列超过 128 条请求时，高开销的树排序会自动回退为 `FCFS`**，防止 CPU 调度排序耗时反噬 GPU 重叠窗口。

面对同一时刻扎堆涌入、共享长前缀但**基数树里尚未落盘**的多条并发请求（例如批处理同一份 4,096 token 系统文档的 4 条并发查询），常规调度会把 4 条塞进同一个 Prefill 批里把公共前缀白算 4 遍。SGLang 的**批内前缀缓存**（In-Batch Prefix Caching）专门拦截共享未命中前缀达到 32 token 及以上的并发组：只放行 1 条领头请求先算并写入 RadixCache，把同组其余请求标为 `temporary_deprioritized` 暂缓一拍；等领头请求写完前缀树，后续请求立即零重算命中。按第 5 章实测，4 条共享 2,400 token 前缀加 1,650 token 后缀的请求可直接省下 **44.4%** 的 Prefill 计算量（4,096 共享加 1,024 后缀时更省下 **60.0%**）。

### 1.2 `PrefillAdder` 四重预算与易踩的状态语义

一个广泛流传的误解是「开启 Mixed Chunk 后，`PrefillAdder` 会按比例保证 Decode 的 GPU 算力份额」。事实恰恰相反：**`PrefillAdder` 只做 KV 显存与单步 token 数预算守恒，并不分配 GPU SM 算力份额**——Decode 的延迟保护完全依赖把 `--chunked-prefill-size` 压小来间接限制单步 Prefill 的耗时上限。

接纳每条等待请求时，`PrefillAdder` 严格按两步推进：
1. **先锁前缀再算账**：先调用 `_lock_node` 锁定该请求在 RadixCache 中已命中的前缀节点，避免在同轮预算扣减和显存驱逐过程中把刚命中的前缀误驱逐掉；此时可用 KV 总量口径为 `available = allocator.available_size() + tree_cache.evictable_size()`。
2. **四重预算同步扣减**：维护 `rem_input_tokens`（单步总输入 token 限额）、`rem_chunk_tokens`（切块预填充单步限额）、`cur_rem_tokens`（当前物理页即时可分配额）与 `rem_total_tokens`（计入未来输出预留的总额）。其中待扩展长度按页大小向上对齐为 `paged_extend = ceil(extend_len / page_size) * page_size`，预期输出预留先经 `CLIP_MAX_NEW_TOKENS = 4096` 截断防止单条巨长 `max_tokens` 把整卡锁死。更精妙的是**中间分块不预留输出显存（`reserved_output = 0`）**，只有落到最后一块即将转入 Decode 时才扣减输出预留额。

读源码或二开调度器时，务必盯紧 `PrefillAdder` 的三个返回枚举值：`CONTINUE`、`NO_TOKEN` 与 `OTHER`。**极易踩坑的一点是：返回 `OTHER` 甚至 `NO_TOKEN` 时，当前这条请求可能已经被切成中间块正式提交进本轮 batch 了**——返回非 `CONTINUE` 仅表示「预算已被这一条填满，循环不要再看下一条」，与「当前请求被拒绝」完全是两回事。

### 1.3 `PrefillDelayer`：防止跨 DP 注意力同步退化

在 DeepSeek 这类开启多组 DP Attention 与大规模 EP 的集群上，不同 DP 组在某一步的负载天然异步：可能 7 个 DP 组全在跑轻量 Decode（稳稳走在 CUDA Graph 与 DeepEP Low-Latency 极速路径上），偏偏第 8 个 DP 组刚溜进来一条短 Prefill。由于 MoE 专家通信必须跨全组同步，这 1 条偶发 Prefill 会把其余 7 个 Decode 组全部拖出 CUDA Graph，并把 DeepEP 强行降级切回 Normal 模式，全集群单步延迟瞬间暴涨。

`PrefillDelayer` 的解法是在每步前通过 `tp_group` 跨注意力组做一次极小的 6 维状态聚合（形状 `(dp_size_dim, attn_cp * attn_tp, 6)`）：当绝大多数 DP 组都处于纯 Decode 状态时，短暂扣留个别组的零星 Prefill，攒齐多组一起切换或等到窗口期满再统一放行。关键保护上限由 `--prefill-delayer-max-delay-passes`（默认 30 步）与最大延迟毫秒数（默认 5,000 ms）双保险钉死，既守住了全集群的 CUDA Graph 命中率，又防止孤立 Prefill 长时间饿死。

---

## 第 2 章 片内异构流水线 NanoFlow：从三元代价模型到两阶段 MILP

传统推理引擎即便把 CPU 调度开销藏得干干净净，在 GPU 内部依然按算子严格串行：整张卡先跑完 QKV GEMM（此时 HBM 带宽和 NVLink 几乎闲着），再跑 Decode Attention（此时 Tensor Core 闲着），再跑 TP All-Reduce（此时 Tensor Core 与 HBM 一起干等）。实测表明，这种层内串行节拍让昂贵的 Tensor Core 在高达 **60%** 的周期里处于空转状态。

![NanoFlow 把单批拆成异构 Nano-Batch 在片内同时压满算力、带宽与网络](assets/30-nanoflow-scheduler-plugins/fig-02.svg)

### 2.1 全局三元代价模型与理论吞吐天花板

**NanoFlow** 的突破点在于把重叠粒度从「批间」与「CPU-GPU 间」进一步下沉到**单卡单步内部的算子级异构并发**。评估一个固定稠密批大小 $`B_{\text{dense}}`$ 在 $`N_{\text{GPU}}`$ 张卡上跑完一整遍模型前向的三项物理时间下界：

$$
T_{\text{compute}} \approx \frac{2 \, B_{\text{dense}} \, P}{\text{Compute}_{\text{group}}}, \qquad
T_{\text{mem}} = \frac{\text{MemSize}}{\text{MemBW}}, \qquad
T_{\text{net}} \approx \frac{4 \, N_{\text{GPU}} \, B_{\text{dense}} \, D \, S_{\text{type}} \, L}{\text{NetBW}}
$$

任何调度方案的单步迭代耗时都不可能突破三者的最大值下界 $`T_{\text{iter}} \ge \max(T_{\text{compute}}, T_{\text{mem}}, T_{\text{net}})`$。定义访存计算比：

$$
T_R = \frac{T_{\text{mem}}}{T_{\text{compute}}}
$$

- 当 $`T_R < 1`$ 时，系统处在**计算主导区**，说明有富余的 GEMM 计算时长可以把访存密集的 Decode Attention 和网络密集的 TP Collective 藏进去；
- 当 $`T_R > 1`$ 时，系统已经落入纯 HBM 带宽墙，单靠算力重叠无法再进一步压缩下界。

据此还能直接算出每张卡的理论吞吐绝对天花板：

$$
Q_{\text{per GPU}} \approx \frac{\text{Compute}_{\text{group}}}{2 \, P \, N_{\text{GPU}}}
$$

以 8 张 H100（单卡 BF16 989 TFLOPS）跑 LLaMA-2 70B（$`P = 70\text{B}`$）为例，单卡理论峰值约 7,064 tok/s；当 $`B_{\text{dense}} = 2048`$ 时，$`T_{\text{compute}} = 36.24\text{ ms}`$、$`T_{\text{mem}} = 17.76\text{ ms}`$（$`T_R = 0.49 < 1`$）、$`T_{\text{net}} = 23.86\text{ ms}`$，具备极佳的片内异构重叠空间。

### 2.2 Nano-Batch 切分与两阶段 MILP 搜索

为了在单层内同时跑起不同硬件属性的算子，NanoFlow 把原本 2,048 token 的大混合批拆成 2 到 4 个不对称的 **Nano-Batch**（例如 768 加 1,280，步长按 128 对齐 GEMM 硬件分块）。当 Nano-Batch A 正在跑计算密集的 QKV 或 FFN GEMM 时，Nano-Batch B 同步在同一张 GPU 上跑访存密集的 Decode Attention 或网络密集的 All-Reduce。

手工排布几十个微算子的依赖与 SM 占比几乎不可维护，NanoFlow 采用约 10 分钟即可离线的**两阶段 MILP 求解器**：
1. **第一阶段（找无气泡拓扑结构）**：只允许硬件资源异构的算子并发（禁止两个计算密集 GEMM 互抢 Tensor Core，或两个访存密集算子互抢 HBM），以 128 为步长搜索切分比例，找出理论无气泡的执行排程（在 LLaMA-2 70B 上，前半段注意力区块排成 4 个并发 Nano-Op，后半段 FFN 区块排成 2 个 Nano-Op）。
2. **第二阶段（建模 SM 配额干扰并求解最优份额）**：真实 GPU 上并发的两个核函数共享 L2 缓存与寄存器供电，相互间存在实打实的带宽与发射争用。离线对每对「计算加访存」与「计算加网络」算子扫描 SM 与线程块配额，实测干扰留存曲线（典型情况下把 20% 到 40% 的 SM 份额拨给 Decode Attention 就能吃满约 80% 的峰值 HBM 带宽，同时让并发 GEMM 保留约 80% 的原始算力），把实测表送入第二阶段优化器算出全局最优 SM 配额方案。

### 2.3 运行时三项配套机制、消融账本与适用边界

把离线排程搬到线上运行，还需要三项运行时配合：
- **Decode 优先的固定 $`B_{\text{dense}}`$ 混合批**：每步优先装入全部活跃 Decode 请求，剩余名额用切块 Prefill 填满目标 $`B_{\text{dense}}`$，确保硬件始终稳踩 $`T_R < 1`$ 的高算力区间；
- **允许 +1 冗余 token 的异步调度**：为了彻底隐藏采样结果回传与控制面决策，系统不等本步停止符判断就预先发射下一步；对超过 100 token 的常见输出而言，末尾多算 1 个冗余 token 的开销不到 1%；
- **按层异步 KV 卸载与连续 H2D 聚合**：趁 FFN 计算不碰 KV 缓存的窗口期，后台异步把冷 KV 卸载至主机内存；回拉时先在主机侧拷进一块连续暂存区做单次大包 H2D 传输，再在 GPU 片上散射回各页槽位，比逐页零散发起 H2D 拷贝快 **7 到 10 倍**。

![NanoFlow 消融证明增益纯粹来自异构重叠，只切分不重叠反跌 13.2%](assets/30-nanoflow-scheduler-plugins/fig-03.svg)

图 3 的消融账本戳破了关于 NanoFlow 最常见的误区：**把大 batch 切小本身只会让性能变差（-13.2%），因为小矩阵降低了 GEMM 分块复用率并增加启动开销**；只有叠加网络通信重叠（1.07 倍）和访存重叠（1.17 倍）之后，才反超基线并把端到端效率一路推到理论峰值的 68.5%。同样要认清它的两条硬边界：第一，在低并发轻载场景下，切分与并发干扰反而会让单条请求延迟略高于串行；第二，必须满足 $`T_R < 1`$ 的计算余量前提，若超长上下文让每步彻底卡死在 HBM 带宽上，异构重叠就没有可隐藏的算力掩体。

---

## 第 3 章 MoE 重叠、专家均衡与超长上下文并行

把目光从稠密大模型转向当前主流的大规模 MoE 与 128K 以上超长上下文推理，SGLang 围绕计算通信重叠与负载均衡沉淀了四组高度互补的底层原语。

### 3.1 TBO 批量拐点与 SBO 单批内重叠

- **TBO（Two-Batch Overlap，双批交替重叠）**：把当前批次一分为二成 Micro-Batch A 和 B，在注意力计算、`dispatch` 发送、专家 MLP 计算与 `combine` 归约四个阶段之间交替让出控制权，让一组在等跨机 All-to-All 通信时另一组把张量核吃满。在 Prefill 阶段收益极为惊艳——单步容量可从 8K 翻倍至 16K、吞吐跃升 **27% 到 40.5%**。但进入 Decode 阶段时存在一条凶险的**批量拐点（64 到 128 tok/GPU）**：每卡只有 32 个 token 时硬拆成两份 16 token 微批，张量核严重吃不饱且核函数启动开销翻倍，吞吐反而**暴跌 27.0%**；只有并发拉高到 128 到 256 tok/GPU 以上，TBO 才展现出 **+25.5%** 的显著收益。

![TBO Decode 存在 64–128 tok/GPU 批量拐点，小批量开启反倒倒退 27%](assets/30-nanoflow-scheduler-plugins/fig-04.svg)

- **SBO（Single-Batch Overlap，单批内重叠）**：为了填补 TBO 在中小批量下的空白，SBO 干脆不拆批，而是利用 MoE 层内部本身就相互独立的数据流——例如 **Shared Expert（共享专家）** 或独立分支的 **Down GEMM**——经由 Token Dispatcher 暴露的四枚回调钩子（`pre_dispatch`、`post_dispatch`、`pre_combine`、`post_combine`），在发起异步 `dispatch` 与 `combine` 通信的空隙直接穿插执行同批内的独立计算，既免去小批量拆微批的 GEMM 退化，又抹平了通信等待。

### 3.2 DeepEP 双模切换与 EPLB 贪心专家副本均衡

大规模 EP 的网络通信由 **DeepEP** 提供两套截然不同的物理模式：
- **Normal 模式**：面向高吞吐 Prefill 与变长动态路由，支持跨节点 token 去重压缩（同一节点内发往同一远端专家的 token 先合并发一份），最大化网络有效带宽；
- **Low-Latency 模式**：面向极致时延的 Decode 阶段，采用预分配的静态收发缓冲区，原生兼容 CUDA Graph 捕获与回放，并提供 `return_recv_hook=True` 接口把接收等待延迟到真正消费前才触发，方便与 SBO、TBO 严密咬合。

即便通信够快，如果路由把四成流量全砸进 2 个热门专家，最慢那张卡依然会卡死全集群。**EPLB（Expert Parallelism Load Balancer）** 在不改动模型数学语义的前提下，为热门专家分配冗余物理副本：按统计窗口内的专家负载权重 $`w_e`$，每次贪心选出当前单副本压力最大的专家 $`e^* = \arg\max_e (w_e / r_e)`$ 并为其增加 1 份副本 $`r_{e^*} \leftarrow r_{e^*} + 1`$，以均值除最大值（`mean / max`）量化均衡度，并在运行期每间隔 **1,000 个前向步**异步重算并平滑切换副本布局。第 5 章模拟验证，8 专家热点场景增配 4 个冗余槽后，均衡度从 0.327 跃升至 **0.655**，最热单槽压力从 420 骤降到 140。

![MoE 与超长上下文的四项并发与均衡原语各守一条瓶颈](assets/30-nanoflow-scheduler-plugins/fig-05.svg)

### 3.3 Context Parallel 双段法：Zigzag 零倾斜与全局 LSE 合并

当单条请求上下文突破 64K 甚至 256K、单卡显存和算力再也装不下时，**Context Parallel（CP）** 沿序列长度维把 KV 拆到 `cp_size` 张卡上，但在 Prefill 与 Decode 两个阶段采用完全不同的均衡与归约算法：
- **Prefill 阶段（Zigzag `2 × cp_size` 配对）**：由于因果注意力第 $`t`$ 个 token 只需看前面 $`t+1`$ 个位置，若按连续序列朴素切给 8 张卡，末号卡的计算量高达首号卡的 15 倍、相对全组均值倾斜 **1.87 倍**。Zigzag 把序列切成 `2 × cp_size` 块，让第 $`r`$ 号卡配对持有头部第 $`r`$ 块和尾部第 $`2 \cdot \text{cp\_size} - 1 - r`$ 块——一轻一重精准互补，所有卡的因果总算量严丝合缝对齐到 **1.00 倍零倾斜**。
- **Decode 阶段（全局 `logsumexp` 精确无损合并）**：每张 CP 卡独立拿当前 Query 对自己分片内的 KV 算出局部注意力输出 $`o_i`$ 与局部对数归一化因子 $`L_i = \log \sum_j e^{s_{ij}}`$，跨卡汇总后用全局 $`L_{\text{global}} = \log \sum_i e^{L_i}`$ 执行精确重缩放：

$$
O = \sum_{i=0}^{\text{cp}-1} \exp(L_i - L_{\text{global}}) \, o_i
$$

该合并在数学上与全量单卡注意力完全等价，第 5 章模拟器的 4 卡 CP 对拍最大绝对误差仅 `2.776e-17`。

### 3.4 vLLM 的对照做法

vLLM 在大规模 MoE 部署中同样接入了 DeepEP 双模通信与 EPLB 动态专家副本放置，并在 V1 引擎里提供双微批（DBO）重叠与 Context Parallel 支持。两边的主要差异落在工程组织与扩展边界上：SGLang 把 Dispatcher 四枚钩子（SBO）、`PrefillDelayer` 跨 DP 状态聚合以及 DP Attention 深度耦合进同一套轻量化 `Scheduler` 与 `ModelRunner` 链路，能极快跟进前沿模型定制需求；vLLM 则倾向通过统一执行器抽象与独立路由网关（如 llm-d）解耦多层状态，维护边界更清晰，但深度定制单层异构流水线时涉及的跨层抽象改动面更大。

---

## 第 4 章 跨硬件扩展底座：TVM FFI 符号绑定与 `entry_points` 延迟插件

推理生态早已不再只有单一厂商的 GPU。要让第三方团队在不 fork 主干、不污染核心 import 路径的前提下，把定制 CUDA、ROCm、NPU 核函数与自有硬件后端平滑接进 SGLang，需要底层算子 ABI 与上层框架发现两套干净机制配合。

![TVM FFI 符号绑定与 entry_points 延迟发现打通零侵入插件生态](assets/30-nanoflow-scheduler-plugins/fig-06.svg)

### 4.1 TVM FFI：AOT 与 JIT 绑定、流透传和符号张量检查

以往写一个定制算子给 PyTorch 或 SGLang 用，动辄要绑死特定版本的 PyTorch C++ ABI（`libtorch` 稍一升级轮子就全部段错误重编）。**TVM FFI** 提供了一层极薄、跨框架稳定的 C ABI 绑定规范：
- **AOT 与 JIT 双路径**：生产发行走 AOT `load()` 直接加载预编译 `.so` 动态库实现零冷启编译；研发探索与硬件特化走 JIT `load_inline()` 现场编译并经 `TVM_FFI_DLL_EXPORT_TYPED_FUNC` 宏导出带类型签名的 C 入口。
- **CUDA Stream 严格透传**：核函数绝不能硬编码发往默认流 `stream 0`，必须通过 `TVMFFIEnvGetStream` 获取调用方 PyTorch 当前绑定的活跃 CUDA Stream——否则不仅会在并发执行时引发隐蔽的数据竞态，更会在 SGLang 开启 CUDA Graph 捕获或回放时直接崩溃。
- **入口符号化 `TensorMatcher` 断言**：在算子入口用声明式符号维度（例如校验输入 `x` 为 `("M", "K")`、权重 `w` 为 `("K", "N")`，统一为 `bf16`、内存连续、同一设备且同一流）一次性拦住维度冲突、非连续张量与跨卡错位，把晦涩的 GPU 非法访存错误提前转化成可读的参数异常。

### 4.2 SGLang 三组 `entry_points` 与延迟门控发现

在 Python 框架层，SGLang 遵循标准打包元数据规范，在外部插件仓库的 `pyproject.toml` 里通过 `[project.entry-points."<group>"]` 声明扩展点，对应三大标准组：
1. **`sglang.srt.platforms`**（入口函数 `activate()`）：注册新加速芯片平台（NPU、XPU、国产 GPU 等），覆写设备检测、默认注意力后端与内存分配器绑定；
2. **`sglang.srt.plugins`**（入口函数 `register()`）：注入自定义量化格式、融合核函数补丁、调度器钩子或观测采集器；
3. **`sglang.serve_backends`**（工厂函数）：扩展服务接入层与定制推理执行后端。

工程实践中有两条必须牢记的铁律：
- **必须经 `pip install -e .`（或标准 wheel 安装）生成 `.dist-info/entry_points.txt` 元数据**——仅仅把插件目录塞进 `PYTHONPATH`，`importlib.metadata.entry_points()` 根本扫描不到任何插件；
- **严格延迟加载与环境变量门控**：启动阶段先按 `SGLANG_PLATFORM` 与 `SGLANG_PLUGINS` 白名单筛选目标名称，再先用 `importlib.util.find_spec()` 探测底层硬件 SDK 是否已安装，最后才真正 `import` 目标模块。这样即便一台机器同时装了多套插件包，未命中的插件绝不会被提前导入，彻底杜绝「import 阶段私自初始化 CUDA 或 NPU 上下文导致主进程多卡绑定失败」的经典惨案。

---

## 第 5 章 模拟器实测输出与不变量验证

运行配套纯标准库 CPU 模拟器与 9 个单元测试：

```bash
cd 30-nanoflow-scheduler-plugins
python3 test_sgl30.py -v
python3 sim_nanoflow_scheduler.py
```

以下为真实运行输出：

```text
=== 1. PrefillAdder 4-Budget Accounting & In-Batch Prefix Caching ===
Chunk 1 (req-long): status=OTHER, extended=2048, kv_committed=2048 (intermediate chunk reserves 0 output; rem_chunk=0)
Chunk 2 (req-long): status=CONTINUE, extended=952, kv_committed=1472 (final chunk includes paged_ext + 512 output)
In-batch prefix dedup (4 reqs x [4096 shared + 1024 suffix]): 20480 -> 8192 tok (-60.0% compute)

=== 2. NanoFlow Intra-Device Heterogeneous Pipeline (LLaMA-2 70B, 8x H100) ===
B_dense=2048: T_comp=36.24 ms, T_mem=17.76 ms (T_R=0.49), T_net=23.86 ms
  Serial=72.64 ms -> NanoFlow=39.86 ms (1.82x), Q_ceil=7064 tok/s/GPU, achieved=6422 (90.9% peak)
  Ablation | Serial baseline (no split)          : 1.000x  (Tensor Core ~60% idle during Attn & TP Comm)
  Ablation | Nano-batch split ONLY (no overlap)  : 0.868x  (-13.2%: smaller GEMM tiles hurt efficiency)
  Ablation | Nano-batch + Network overlap only   : 1.070x  (+7.0%: TP All-Reduce hidden under GEMM)
  Ablation | Nano-batch + Net & Mem overlap      : 1.170x  (+17.0% vs split-free baseline (up to 68.5% ceiling))

=== 3. TBO Decode Inflection, EPLB Greedy Placement & Context Parallel ===
  TBO Decode  32 tok/GPU -> throughput delta: -27.0%
  TBO Decode  64 tok/GPU -> throughput delta: -4.0%
  TBO Decode 128 tok/GPU -> throughput delta: +11.5%
  TBO Decode 256 tok/GPU -> throughput delta: +25.5%
EPLB (8 experts + 4 replicas): replicas=[4, 2, 1, 1, 1, 1, 1, 1], balance(mean/max) 0.327 -> 0.655, max_load 420.0 -> 140.0
Prefill CP=8 (32K causal): naive max/mean=1.87x -> Zigzag 2*CP max/mean=1.00x
Decode CP=4 global LSE merge max abs error vs full attn: 2.776e-17

=== 4. TVM FFI Symbolic TensorMatcher & SGLang Lazy Plugin Registry ===
TVM FFI matched symbolic dims: {'M': 128, 'K': 4096, 'N': 1024}, stream=7
Activated -> platforms=[], plugins=['quant:registered'], backends=['edge_gw:ready'] | loaded_modules=['quant_pkg.plugin:register', 'edge_pkg.gw:create']
```

四组结果精确验证了每一章的核心数学与系统不变量：
- **四重预算状态机**：第 1 块 2,048 token 返回 `OTHER`（因为 `rem_chunk_tokens` 已归零），但已真实提交 2,048 个 KV 槽且不预留输出；第 2 块收尾 952 token 按 16 页对齐为 960 再加 512 输出预留，准确扣减 1,472 槽；
- **NanoFlow 算力余量与消融**：LLaMA-2 70B 在 `B_dense = 2048` 下 $`T_R = 0.49 < 1`$，理想重叠模型较串行提速 1.82 倍；四档消融清楚证实只切分不重叠反而跌到 0.868 倍；
- **MoE 与 CP 均衡**：EPLB 给最热的两个专家分别扩到 4 副本与 2 副本，把热点峰值压至三分之一；Zigzag 2×CP 把 32K 因果倾斜精确抹平到 1.00 倍，全局 LSE 合并达到浮点机器精度极限 `2.776e-17`；
- **延迟插件注册**：缺底层 `npu_sdk` 的平台插件与未在白名单内的重型插件均未出现在 `loaded_modules` 中，全程零误导入。

---

## 第 6 章 生产配置模板、排障表与上线核对清单

### 6.1 大规模 MoE 与插件化部署起步命令

```bash
# 1. 大规模 MoE 开启 DP Attention + PrefillDelayer + DeepEP + EPLB + 批内前缀去重
sglang serve \
  --model-path deepseek-ai/DeepSeek-V3 \
  --tp 8 --ep-size 8 --attn-dp-size 8 \
  --enable-dp-lm-head \
  --deepep-mode auto \
  --enable-eplb \
  --eplb-rebalance-num-iterations 1000 \
  --enable-prefill-delayer \
  --prefill-delayer-max-delay-passes 30 \
  --schedule-policy lpm \
  --enable-two-batch-overlap \
  --host 0.0.0.0 --port 30000

# 2. 开发与激活外部 SGLang 插件（必须安装元数据，按环境变量白名单延迟加载）
pip install -e ./my-sglang-plugin
SGLANG_PLUGINS="custom_quant" sglang serve --model-path Qwen/Qwen3-32B
```

### 6.2 常见故障现象与排障速查表

| 线上现象 | 高概率根因 | 排查与修复动作 |
|---|---|---|
| 开启 TBO 后在线解码吞吐反而掉两成 | 线上稳态每卡并发低于 64 token，拆双批饿死张量核 | 查每步 `running_reqs / dp_size`，低批量关闭 TBO 或改用 SBO 单批内重叠 |
| DP Attention 集群偶发全员延迟飙升 | 个别 DP 组零星 Prefill 把其余 Decode 组拖出 CUDA Graph | 开启 `PrefillDelayer`，核查 `max_delay_passes` 与 DeepEP 是否频繁切回 Normal |
| 长请求在高并发短请求下迟迟不返回 | 缓存优先或短任务优先策略造成长请求饥饿 | 切换 `--schedule-policy hrrn` 平衡缓存复用与长请求等待比 |
| 定制 TVM FFI 核函数一开 CUDA Graph 就崩溃 | 核函数硬编码发往 `stream 0`，未透传 PyTorch 捕获流 | 改用 `TVMFFIEnvGetStream` 取当前流，并在入口启用 `TensorMatcher` 流一致性校验 |
| 插件放进 `PYTHONPATH` 后 SGLang 毫无反应 | 未生成 `.dist-info/entry_points.txt` 元数据或被环境变量过滤 | 运行 `pip install -e .`，用 `importlib.metadata.entry_points(group=...)` 自检 |

### 6.3 上线前核对清单

- **调度退化与预算核对**：确认高负载排队超过 128 条时允许自动回退 FCFS，核查 `--chunked-prefill-size` 已按目标 ITL 上限收紧（勿指望 `PrefillAdder` 限制 Prefill 算力占比）。
- **片内重叠前提校验**：引入 NanoFlow 或 TBO 前，先算清目标模型在稳态并发下的 $`T_R`$ 与每卡 token 数，确认落在 $`T_R < 1`$ 与 TBO 正收益拐点（≥ 128 tok/GPU）右侧。
- **EPLB 周期与热点压测**：用生产真实路由分布压测验证 EPLB 1,000 步重平衡周期不会引入明显抖动，核查最热专家副本槽负载均衡度是否稳定高于 0.6。
- **CP 数值等价对拍**：开启 Prefill Zigzag 与 Decode CP 时，按 SGL-29 的 Teacher Forcing 流程与单卡参照对拍，确认全局 LSE 合并无精度漂移。
- **插件隔离与零副作用导入**：在不带目标加速卡的 CI 节点上执行 `import sglang`，确认所有第三方插件通过 `find_spec` 门控安静跳过、零 GPU 上下文初始化。

### 6.4 诚实清单与参考文献

- **仿真模型与实机差异声明**：第 5 章输出由 `30-nanoflow-scheduler-plugins/sim_nanoflow_scheduler.py` 在 CPU 上离线核算，用于精确验证 `PrefillAdder` 预算状态机、NanoFlow 三元代价下界、TBO 拐点形态、EPLB 贪心均衡、CP Zigzag 算量与全局 LSE 无损合并。真实集群上 SM 配额干扰曲线与跨机 RDMA 拥塞因硬件批次、NVLink 拓扑和驱动版本而异，生产参数需按实机压测校准。
- **NanoFlow 与主干演进边界**：NanoFlow 原论文针对稠密大批量高吞吐场景设计，其离线两阶段 MILP 排程依赖固定模型形状与稳定高并发；在多变长动态流量下，SGLang 主干更常采用 TBO、SBO 与 PD 分离按负载自适应组合。

**参考文献**

- [[1]](https://arxiv.org/abs/2408.12757) Zhu K, et al. NanoFlow: Towards Optimal Large Language Model Serving Throughput. OSDI / arXiv (2024)
- [[2]](https://github.com/sgl-project/sglang/blob/13e05b5/python/sglang/srt/managers/schedule_policy.py) SGLang 源码（提交 `13e05b5`）— `schedule_policy.py`（`SchedulePolicy`、`PrefillAdder` 与批内前缀去重）
- [[3]](https://github.com/deepseek-ai/DeepEP) deepseek-ai — DeepEP: Efficient Expert-Parallel Communication Library (Normal & Low-Latency Modes)
- [[4]](https://github.com/deepseek-ai/EPLB) deepseek-ai — EPLB: Expert Parallelism Load Balancer
- [[5]](https://tvm.apache.org/) Apache TVM — TVM FFI ABI & Symbolic Tensor Binding Specification
- [[6]](https://packaging.python.org/en/latest/specifications/entry-points/) Python Packaging User Guide — Entry Points Specification (`pyproject.toml`)

---

[在 Colab 里跑本章 CPU 练习](https://colab.research.google.com/github/zyaochen/zero-to-sglang/blob/main/colab/30-nanoflow-scheduler-plugins.ipynb) · [上一章](./29-determinism-alignment-benchmark.md) · [目录](./README.md)
