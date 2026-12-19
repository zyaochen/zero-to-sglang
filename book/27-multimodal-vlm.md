# SGL-27｜专题｜多模态 VLM 推理：视觉编码预算、Radix 图像前缀树与混合分块调度

> **主张（一句话结论）**：在 SGLang 主干 `13e05b5`（发行版 `v1.0.0`）上部署多模态视觉语言模型（VLM），性能瓶颈与显存风险会同时发生在语言主干之外的三处——TokenizerManager 的 CPU 图像解码、ViT 视觉编码器的原子激活突发，以及动态分辨率视觉 token 对 KV 池与混合 GDN 状态槽的挤占。把图像像素内容哈希写入 `pad_value` 并放进按页索引的 RadixCache，能在 URL 轮换或 base64 传输下保持 58.0% 到 80.0% 的视觉前缀命中率；把单步混合分块的视觉预算压到 2 张图以内，可把并发解码 ITL P99 从 242.2 ms 降到 84.3 ms，同时把 ViT 瞬时激活峰值压缩 75%。
>
> **阅读地图**：导读先给 5 条量化结论与配套练习入口；第 1 章拆开 VLM 请求进入 SRT 三进程后冒出的三处新瓶颈；第 2 章讲清 `MultimodalInputs`、`pad_value` 占位符、按页索引 Radix 树的前缀匹配与加锁驱逐，并在 2.4 节对比 vLLM V1 的满块链式哈希与 `EncoderCacheManager`；第 3 章走读 `srt/managers/mm_utils.py`、`srt/mem_cache/radix_cache.py` 与 `PrefillAdder` 的视觉分块协同约束；第 4 章核算动态分辨率切块、ViT 激活峰值、视觉嵌入缓存与混合 GDN 双池比例迁移的完整账本；第 5 章贴出离线 CPU 模拟器实跑结果，横向对比无缓存、纯 URL 缓存与 Radix 内容哈希在三类视觉业务下的命中率与 TTFT；第 6 章给出生产调参、排障表与上线核对清单。
>
> **配套代码**：[27-multimodal-vlm](../27-multimodal-vlm)（含 `sim_vlm_radix.py`、`test_vlm_radix.py` 与 17 个单元测试），以及 [Colab Notebook](../colab/27-multimodal-vlm.ipynb)

## 导读：五条量化结论

1. **视觉请求打破纯文本调度假设**：一张 1280×720 截图按 28×28 合并步长展开为 1,196 个视觉 token 和 4,784 个 ViT 原始 patch；单批涌入 16 张 1920×1080 图像时，InternVL3-78B 的 ViT 瞬时激活峰值高达 10.04 GiB，迫使 `--mem-fraction-static` 从纯文本常用的 0.88 下调到 0.78，否则首次高峰就会在 ViT 前向阶段触发显存溢出。
2. **内容哈希占位符让图文共用一棵按页 Radix 树**：在 `page_size=16` 下，SGLang 用首页完整元组 `tuple(key[:page_size])` 索引子节点，避免不同图像共享前缀标记 `<|vision_start|>` 时在页内冲突。即使客户端每次把同一张截图换上新签名 CDN 链接或 base64 编码，内容哈希 `pad_value` 仍可在多轮看图追问中命中 80.0% 视觉 token，把平均 TTFT 从 35.1 ms 压到 11.1 ms（降低 68.4%）。
3. **边界页截断决定了多图场景要不要配视觉嵌入缓存**：在 `page_size=16` 的多图锚点对比中，第二张锚点图末尾若落在与第三张变动候选图共用的同一页内，整页失配会让视觉 KV 命中率保持在 58.0%，而整图跳过 ViT 的比例只剩 29.2%。改用 `page_size=1` 或启用视觉嵌入缓存 `mm_embedding_cache` 可补回这部分 ViT 复算。
4. **单步 ViT 图像限流是并发解码平滑度的开关**：当 33% 流量为 4 到 8 图多模态请求且与长解码混跑时，关闭分块（`--chunked-prefill-size -1`）会把并发解码 ITL P99 拖到 242.2 ms；设分块 4096 且单步限 2 张图后，ITL P99 降至 84.3 ms（降幅 65.2%），峰值 ViT 瞬时显存从 1.79 GiB 压到 0.45 GiB，代价是 VLM 中位 TTFT 从 198.9 ms 升至 297.4 ms。
5. **图像把混合 GDN 模型从状态受限推向 KV 受限**：在 Qwen3.8-27B 与 Qwen4-35B-A3B 这类混合线性注意力视觉模型上，每条请求的 GDN 状态槽固定，但 4 到 5 张高清图会把输入长度从 1K 推到 6K 以上，使 Qwen4-35B-A3B 的理想状态与 KV 显存配比从 1.55 骤降到 0.26；套用纯文本短对话切池比例会迅速把全注意力 KV 池打穿。

---

## 第 1 章 问题域：VLM 请求进入 SRT 三进程后的三处新瓶颈

在 [SGL-04｜原理｜请求旅程：从 HTTP 到流式返回](./04-request-path.md) 里，一条纯文本请求的 CPU 成本几乎只剩 BPE 分词和反分词，几百微秒就能通过 ZMQ 送进 Scheduler，GPU 端也只有一套同质化的 Transformer 层在持续运转。多模态 VLM 接入同一套 SRT 三进程架构之后，这三个假设同时失效：输入字节体积放大了三个数量级，前向计算多出一整套非自回归的视觉编码塔（ViT + 跨模态投影器），而单条请求的 token 膨胀速度比纯文本高出一个量级。

![图像解码与 ViT 突发放进了 SRT 三进程的新瓶颈](assets/27-multimodal-vlm/fig-01.svg)

### 1.1 第一处瓶颈：TokenizerManager 进程内的 CPU 图像解码饥饿

纯文本请求在 HTTP 入口只需解析几 KB 的 JSON 字符串。VLM 请求携带的往往是数 MB 的 JPEG、PNG 或多帧视频切片，传输形态分为远端对象存储 URL 与内联 `data:image/...;base64` 两类。在 SGLang 的三进程拆分里，图像下载、Base64 解码、PIL 或 OpenCV 解压缩、动态分辨率缩放（Smart Resize）、归一化以及像素字节哈希全部压在 `TokenizerManager` 所在的 CPU 进程池里完成。

这里藏着一个极易被误判成 GPU 变慢的线上故障模式。按实测口径，一张 1280×720 的 JPEG 在单核 CPU 上完成解码、按 28 倍数重采样并做归一化约耗时 4 到 6 ms；若客户端一次请求发来 16 帧视频或 8 张高清发票，单条请求就要吃掉 35 到 50 ms 的纯 CPU 算力。如果服务部署在 CPU 核数紧张的容器里，或者没有为 `TokenizerManager` 配置足够的多进程图像预处理工作线程，高并发多模态请求会把 Python 事件循环与 ZMQ 序列化彻底堵死。此时观察 GPU 监控会看到极其反常的画面：SM 利用率跌到 20% 以下，KV 池空空如也，可客户端侧的 TTFT P99 却飙升到数秒。

### 1.2 第二处瓶颈：ViT 视觉编码的原子突发与瞬时显存尖峰

图像经过预处理变成像素块（patch）张量送入 Scheduler 所在的 GPU 进程后，不能直接拼进大语言模型的词嵌入表，必须先穿过视觉编码器（例如 Qwen-VL 系列的 27 层或 32 层 ViT，或者 InternVL3 的 6B 规模 InternViT-6B）和跨模态 MLP 投影器，产出与语言模型隐藏维对齐的视觉嵌入向量。

ViT 前向与语言模型的 Prefill 有两个本质区别：

1. **计算粒度不可半图拆分**：语言模型的 Prefill 可以按任意 token 边界切进 `--chunked-prefill-size`（见 [SGL-06｜原理｜Chunked prefill：切块大小、mixed chunk 与 TTFT / ITL 的取舍](./06-chunked-prefill.md)），但一张完整图像内部的二维空间 patch 之间存在双向自注意力（即便采用了局部窗口注意力，全局合并层仍覆盖整图）。因此调度器只能以**整张图像**为最小原子单位把视觉编码塞进某一个调度步，无法把半张图留在当前步、把另一半推到下一步。
2. **激活显存随并发图像数瞬时抬升**：SGLang 在启动时通过 `--mem-fraction-static` 把绝大多数可用显存预先切给了模型权重和 KV 池，只留下一小块动态余量给 CUDA 上下文、CUDA Graph 和前向激活工作区。纯文本推理下，分块 prefill 把单步激活张量严格封顶在 `chunk_size × hidden_size`；可一旦某个调度步里同时挤进 16 张高分辨率未缓存图像，ViT 的 QKV 投影缓冲、4 倍中间维 MLP 激活、非窗口全局注意力矩阵以及像素暂存区会在几十毫秒内叠出 4 到 10 GiB 的瞬时显存尖峰，叠加 PyTorch 缓存分配器在动态分辨率下的碎片放大，极易直接触发 `CUDA out of memory`。

### 1.3 第三处瓶颈：视觉 token 对 RadixCache 容量与 PrefillAdder 预算的双向挤占

动态分辨率视觉模型（如 Qwen2.5-VL、Qwen3.8-27B、Qwen4-35B-A3B）为了看清文档小字和表格细线，按像素面积动态切分视觉 token。以 28×28 合并步长为例，一张 640×360 视频帧只占 299 个 token，而一张 1280×720 截图会展开为 1,196 个 token，一张 1920×1080 高清报表即便按上限截断也会吃满 1,280 个 token。用户随手贴入 4 张截图加 200 字提问，表面上是个短对话，实际送进语言模型的 prompt 长度已经冲上 5,000 token。

这会立刻冲击两个底层子系统：第一，如果 RadixCache 认不出两轮对话里的图像内容相同，每轮追问都会把整套图像 KV 重算一遍并重复占用显存池，几轮下来就把本来留给并发用户的 KV 池洗空；第二，进入 `PrefillAdder` 的多图请求会瞬间吃干单步 token 预算，若调度器只按纯文本 token 预算放行而忽略单步 ViT 编码耗时，正在执行解码的几十条文本请求就会被一次长达上百毫秒的视觉编码步硬生生卡住，导致流式输出的字间延迟（ITL）剧烈抖动。

> **本章收束**：VLM 给 SGLang 带来的增量复杂度集中在三处——CPU 侧解码排队、GPU 侧 ViT 原子突发、以及高倍率视觉 token 对 KV 缓存池的冲刷。想在不牺牲并发文本解码体验的前提下接住多模态流量，第一步必须让 RadixAttention 真正看懂图像前缀，这是第 2 章要拆解的核心机制。

---

## 第 2 章 RadixAttention 接住图像前缀的机制与 vLLM V1 对照

在 [SGL-08｜原理｜RadixAttention：基数树的匹配、插入、加锁与驱逐](./08-radix-attention.md) 里，基数树的边键是一串正整数词表 token ID。可多模态分词器在展开一张图像时，只会在 `input_ids` 里重复填入一长串一模一样的占位符，例如 1,196 个连续的 `<|image_pad|>`（假设 ID 为 151655）。如果直接拿这条原始 `input_ids` 去查 RadixCache，灾难会立刻发生：**所有尺寸相同的不同图片都会命中彼此的 KV 缓存**，模型看着发票 B 却读出前一条请求里发票 A 的注意力键值，输出彻底错乱。

### 2.1 `MultimodalInputs` 与 `pad_value` 视觉内容哈希占位符

SGLang 用一个非常克制且统一的设计化解了这个问题：不另起一套独立的视觉 KV 树，而是把图像内容的密码学哈希折算成唯一整型占位符 `pad_value`，直接覆写进请求送往 RadixCache 的匹配键序列里。

具体流转分三步：

1. **提取稳定内容指纹**：`TokenizerManager` 解码图像像素后，对图像原始字节（或标准化后的像素张量与目标尺寸）计算 SHA-256 哈希，截断折叠为一个不会与正常词表正整数 ID 冲突的 61 位整型标识 `pad_value`（在模拟器 `sim_vlm_radix.py` 中显式映射为负整数范围，与正整数词表天然隔离；在主干源码中则由 `MultimodalDataItem.hash` 与 `pad_value` 字段承载）。
2. **展开位置感知的占位序列**：单张图像占用的 $`N_v`$ 个连续 `<|image_pad|>` 位置，按 `pad_value` 加上图像内相对偏移展开为唯一序列，前后紧挨模型自带的 `<|vision_start|>` 与 `<|vision_end|>` 边界标记。这样既保证两张不同像素内容的图片在任何位置都不会发生键值碰撞，又保证同一张图哪怕分辨率裁剪参数变化，也会因哈希输入包含目标尺寸而安全隔离。
3. **跨传输形态的内容不变性**：实际业务里，多轮看图追问常通过带短期签名的对象存储 URL（如 `?sig=rot_2`）或客户端重新编码的 base64 字符串反复提交同一张截图。纯 URL 字符串缓存一旦遇到签名轮换或 base64 封装就会 100% 失效；内容哈希绑定的是像素本身，无论外层传输协议怎么变，算出的 `pad_value` 完全一致。

### 2.2 按页索引的统一前缀树：首页元组消除页内视觉冲突

把文本正整数 ID 与图像 `pad_value` 混编进同一条序列后，RadixCache 就可以用同一套 `match_prefix`、`insert`、`inc_lock_ref` 和 `evict` 原语同时管理图文前缀。然而当引擎为了配合 FlashInfer 或 Qwen4 QSA 索引器而启用 `page_size > 1`（典型值 16 或 64）时，一个极其隐蔽的树分裂边界就会冒出来。

![内容哈希占位符让文本与图像共用一棵按页索引的 Radix 树](assets/27-multimodal-vlm/fig-02.svg)

看图中的真实场景：所有请求共享一段 128 token（正好 8 页）的系统提示词，第 129 个位置（第 9 页的第 0 个槽位）放的是模型固定的图像起始标记 `<|vision_start|>`（ID 为 151652），紧接着第 130 个位置起才是图像 A 或图像 B 各自的 `pad_value`。如果基数树的子节点字典仍像 `page_size=1` 那样只用单条边的第 0 个 token（即 `key[0]`）做字典键，就会发生致命冲突：

- 图像 A 已经挂在系统提示节点下的 `children[151652]`；
- 图像 B 同样以 151652 开头，去查 `children[151652]` 时只和图像 A 匹配了 1 个 token，向下按 `page_size=16` 对齐后公共长度归零，无法在页边界分裂，结果图像 B 根本插不进这棵树。

SGLang 在 `srt/mem_cache/radix_cache.py` 里的标准解法是 `get_child_key_fn`：当 `page_size > 1` 时，子节点字典直接使用整条边的**首个完整页元组 `tuple(key[:page_size])`** 作为索引键，放弃单 token 首键。于是图像 A 的第 9 页键为 `(151652, pad_A_0, ..., pad_A_14)`，图像 B 的第 9 页键为 `(151652, pad_B_0, ..., pad_B_14)`，二者天然成为系统提示节点下互不干扰的兄弟分支。配套模拟器 `sim_vlm_radix.py` 的单测 `test_sibling_images_do_not_collide_on_vision_start_token` 专门钉住了这一不变量。

### 2.3 引用计数加锁与面向高 ViT 成本的驱逐优先级

在多轮看图或并行对比场景中，一条新请求命中某个图像前缀节点后，Scheduler 立即沿命中叶子向根节点调用 `inc_lock_ref` 给整条路径加锁。只要这条请求还在运行批次中读取该图像的 KV，哪怕显存池告急触发 LRU 驱逐，`evict` 堆也会严格跳过所有 `lock_ref > 0` 的节点，确保在途请求的图像 KV 不会被中途覆盖。请求结束或被 retract 后再对称调用 `dec_lock_ref` 解锁，让出驱逐资格。

驱逐顺序上，纯文本与多模态还有一个显著成本差：重算 1,000 个文本 token 只需跑一次语言模型 Prefill（H100 FP8 上约 9.2 ms），而重算 1,000 个视觉 token 还要额外支付一次完整的 ViT 前向编码（约 12 到 15 ms，InternViT-6B 更重）。在等长节点间，保留带图像的前缀节点往往比保留纯文本尾部更划算。我们在模拟器里通过 `image_evict_weight`（图像占比加权时间戳偏移）复现了这种代价感知 LRU 策略：在显存压力逼近上限时优先清理低复用纯文本叶子，把高编码成本的共享图像前缀留在 GPU 池中更久。

### 2.4 vLLM 的做法：满块链式哈希与独立 `EncoderCacheManager`

把同一个多模态缓存问题摆到 vLLM V1 旁边对照，两套引擎走出了两条非常清晰且各有代价的工程路线。

![SGLang 内容哈希树与 vLLM V1 满块链式哈希的分工取舍](assets/27-multimodal-vlm/fig-03.svg)

| 工程维度 | SGLang（`RadixCache` + `pad_value`） | vLLM V1（满块链式哈希 + `EncoderCacheManager`） | 工程取舍与适用边界 |
|---|---|---|---|
| KV 前缀寻址 | 像素内容哈希写入 `pad_value`，与文本 token 共用一棵按页索引的压缩 Radix 树 | 把多模态内容哈希混入固定块（通常 16 token）的链式块哈希 `BlockHash`，存入扁平 `BlockPool` 哈希表 | SGLang 天然支持按最长前缀树结构做 LPM 批排序；vLLM 哈希表查找为严格 $`O(1)`$ 且无树分裂开销 |
| 视觉编码器缓存 | 默认依托 Radix KV 命中直接跳过整图 ViT，辅以可选的 `mm_embedding_cache` 缓存投影后视觉嵌入 | 显式拆分出独立的 `EncoderCacheManager` 与 `--mm-encoder-tp-mode`，在块 KV 池之外单独预算管理视觉嵌入生命周期 | 当同一张图出现在不同文本之后（前缀不匹配）或跨多图重排顺序时，vLLM 的独立编码缓存仍可跳过 ViT |
| 边界页失配影响 | `page_size=16` 或 64 时，图像尾部与变动后缀共页会导致最后几 token 失配，若无嵌入缓存会迫使整图重跑 ViT | 同样受块对齐约束影响 KV 命中，但 `EncoderCacheManager` 按整图哈希独立命中，仍可免去 ViT 重算 | 多图乱序组合或 `page_size=64`（如 Qwen4）场景，SGLang 需要开启视觉嵌入缓存补齐短板 |
| 调度器耦合度 | `PrefillAdder` 与 LPM 调度策略直接复用同一棵 Radix 树，单机与 `sgl-router` 树结构一脉相承 | 调度器同时维护 `max_num_batched_tokens` 与 `max_num_encoder_input_tokens` 两套独立预算 | vLLM 双预算对超重 ViT 模型的编码限流边界更显式，SGLang 的树视图在多轮共享前缀上调度聚合度更高 |

对照下来，两边选择相同的部分由物理规律决定：两家都放弃了纯 URL 匹配，统一采用像素内容哈希防止跨图碰撞，且都强制按页或块对齐寻址以适配分页注意力内核。两边分叉的部分则揭示了代价落点：SGLang 把视觉缓存统进一棵 Radix 树，换来了图文一体的 LPM 调度和极简路径；vLLM 把编码器嵌入缓存拆成独立预算池，多出一套显存配额管理，却在“同一张图被放进不同前缀位置”的非前缀复用场景里稳稳保住了 ViT 跳过率。

> **本章收束**：用像素内容哈希替换占位符并按首页元组索引子节点，让 SGLang 用一套 RadixCache 统一接住了文本与图像前缀。下一步要沿着主干源码，看清这些结构体如何串联起预处理、分块预算与视觉注意力后端。

---

## 第 3 章 源码脉络与混合分块调度

按 [SGL-00](./README.md) 的阅读约定，本节以主干提交 `13e05b5`（发行版 `v1.0.0`）的类名、函数名和模块边界为锚点，不依赖易失效的行号，沿一条多模态请求从接入到前向的执行链走完四个关键模块。

### 3.1 `srt/managers/mm_utils.py` 与 `MultimodalInputs` 数据流

多模态请求的预处理数据结构集中在 `python/sglang/srt/managers/mm_utils.py` 以及对应模型的 `multimodal_processors/` 实现里。一条包含图像或视频帧的 OpenAI 兼容请求抵达 `TokenizerManager` 后，主干依次执行四个动作：

1. **解析与异步解码**：`MultimodalProcessor` 调用具体模型（如 `Qwen2VLImageProcessor`、`InternVLProcessor`）的 `process_mm_data_async`，把 URL、本地路径或 base64 字符串解码成像素张量，并按模型的 `min_pixels` 和 `max_pixels` 规则计算二维网格 `(grid_t, grid_h, grid_w)`，从而确定展开后的视觉 token 精确数量 $`N_v`$。
2. **封装 `MultimodalInputs` 与计算哈希**：每张图像被包装为一个 `MultimodalDataItem`，记录模态类型（`IMAGE` / `VIDEO` / `AUDIO`）、原始特征张量、在 `input_ids` 中的起止偏移量 `offsets` 以及基于像素内容算出的 `hash` 与 `pad_value`。整条请求的所有视觉条目汇总进 `MultimodalInputs`，随 `TokenizedGenerateReqInput` 通过 ZMQ 发往 `Scheduler`。
3. **前缀匹配前的占位替换**：进入 `Scheduler` 的 `Req` 对象初始化时，`mm_inputs` 里的每张图像把 `origin_input_ids` 对应偏移区间替换成基于 `pad_value` 的唯一标识。这样 `RadixCache.match_prefix` 完全不需要感知“当前节点是文字还是图片”，一套代码通吃图文混排。
4. **命中裁剪与按需编码**：如果 `match_prefix` 返回的 `matched_tokens` 已经完整覆盖了某张图像的结束偏移，Scheduler 在组装前向输入 `ForwardBatch` 时就会把该 `MultimodalDataItem` 标记为已命中，直接从本次 ViT 待编码列表里剔除，只把真正未命中的图像送进视觉编码器。

### 3.2 `PrefillAdder` 的视觉编码预算与 `--chunked-prefill-size` 协同

请求通过前缀匹配后进入等待队列，由 `srt/managers/schedule_policies/` 排序策略与 `PrefillAdder` 决定当前调度步装入哪些请求。在纯文本模式下，`PrefillAdder` 只需守住两条硬边界：剩余 KV 显存池容量 `rem_total_tokens` 和单步分块预算 `rem_chunk_tokens`（来自 `--chunked-prefill-size`）。多模态请求进来后，必须把第三条物理约束——**图像 ViT 原子编码预算**——叠加上去。

来看一条携带 6 张 1280×720 图像（共 7,176 个视觉 token）与 512 个文本 token 的请求抵达等待队列，而此时运行批次里正有 12 条文本请求在持续解码。如果调度器不做视觉限流，会出现两种极端失衡：

- **极端 A（关闭分块 `--chunked-prefill-size -1`）**：`PrefillAdder` 把 6 张图连同 7,688 个 token 一次性塞进当前步。GPU 先花约 87 ms 原子跑完 6 张图的 ViT，再花约 71 ms 跑完语言模型 Prefill，叠加其他并发请求，这一步总耗时直接飙升到 242 ms 以上。同批里的 12 条解码请求被迫一起空等，ITL P99 瞬间冲破 200 ms 红线。
- **极端 B（机械按小分块强拆单图）**：如果 `--chunked-prefill-size` 设成 1024，比单张 1280×720 图像的 1,196 个视觉 token 还小，而 `PrefillAdder` 拒绝超额放行，请求就会在队列里永久饿死；反之若为单图临时放宽预算，则至少要保证分块值大于单张最大分辨率图像的视觉 token 数（通常建议不低于 2048 或 4096），并按整图数量限制每步送入 ViT 的图片张数。

![单步限 2 张图把混合分块下的解码 ITL P99 压低 65%](assets/27-multimodal-vlm/fig-04.svg)

在 SGLang 的实际混合分块调度里，健康的工作点位于图中的第三条泳道：`--chunked-prefill-size 4096` 配合单步视觉图像上限（或按总视觉 token 折算的编码配额），让 6 张图自然分摊到 3 个连续调度步里完成，每步编码 2 张图并顺带推进全部运行中请求的 1 步解码。第 5 章的离线仿真会给出这四种策略下 ITL P50、ITL P99、VLM TTFT 与峰值 ViT 显存的精确量化对照。

### 3.3 多图与视频执行路径：`--enable-multimodal` 与 `--mm-attention-backend`

在 SGLang v1.0.0 基线上，多数主流视觉模型（如 Qwen2.5-VL、Qwen3.8-27B、Qwen4-35B-A3B、InternVL3）在加载 `config.json` 时会自动识别视觉塔结构并启用多模态路径；对于需要显式打开或定制多模态行为的架构，以及需要切换视觉编码器注意力算子的场景，有两个关键开关值得重点关注：

- **视觉注意力后端 `--mm-attention-backend`**：语言主干的注意力由 `--attention-backend` 控制（如 `flashinfer`、`fa3`、`triton`），但 ViT 编码器内部跑的是双向（非因果）且常带二维旋转位置编码（2D-RoPE）与变长窗口的视觉注意力。SGLang 专门拆出 `--mm-attention-backend`（常见可选值包括 `fa3`、`triton_attn`、`sdpa`、`ascend_attn`），允许你在 Hopper 或 Blackwell 卡上让 ViT 走 FlashAttention-3 变长非因果内核，避开 PyTorch 原生 SDPA 在动态分辨率变长 batch 下的显存拷贝与内核退化。
- **视频抽帧与视觉特征注入**：视频输入在 `TokenizerManager` 阶段按帧率抽帧并折叠时间步（如 Qwen-VL 系列每 2 帧合并为 1 个时间维度 patch），本质上转化为一组带时间编码的连续图像条目进入 `MultimodalInputs`。在语言模型 `forward` 的第 0 层嵌入阶段，`general_mm_embed_routine` 按 `offsets` 掩码把 ViT 投影出的视觉嵌入直接散射写入 `inputs_embeds` 对应的 `<|image_pad|>` 位置，从第 1 层 Transformer 起完全复用了语言主干的 FlashInfer、PagedAttention 和 CUDA Graph 基础设施——唯一要注意的是，带 ViT 前向的混合分块步走的是 Eager 模式，纯解码步依然可以完整命中预捕获的 Decode CUDA Graph。

> **本章收束**：SGLang 在源码层把多模态的“异质性”严格围栏在两个边界内——CPU 侧的 `MultimodalProcessor` 和 GPU 第 0 层之前的 ViT 编码步；越过 `general_mm_embed_routine` 之后，整个语言主干的 RadixCache、页表与注意力内核全部统一复用。要给这套管线定出不爆显存的参数，必须把视觉激活与 KV 显存写进同一张数学账本。

---

## 第 4 章 显存与延时账本：动态分辨率、ViT 峰值与混合 GDN 双池耦合

部署 VLM 最常踩的坑，是拿纯文本模型的 `--mem-fraction-static 0.90` 和纯文本显存公式直接套用到多模态服务上。这一章把视觉 token 展开、ViT 激活峰值、嵌入缓存以及混合 GDN 双池比例偏移全部写成可复算的闭式公式，并与 [SGL-24](./24-qwen38-27b-deploy.md) 和 [SGL-26](./26-qwen4-35b-a3b-deploy.md) 的账本完全对齐。

### 4.1 动态分辨率视觉 token 换算公式

以 Qwen2.5-VL、Qwen3.8-27B 与 Qwen4-35B-A3B 采用的动态分辨率切块（`patch_size = 14`，空间 2×2 合并 `merge_size = 2`，等效步长 $`S = p \cdot m = 28`$ 像素）为例，给定一张分辨率为 $`W \times H`$ 的图像，其原始网格视觉 token 数 $`N_{\text{raw}}`$ 与截断后的有效视觉 token 数 $`N_v`$ 为：

$$N_{\text{raw}} = \left\lceil \frac{W}{p \cdot m} \right\rceil \times \left\lceil \frac{H}{p \cdot m} \right\rceil$$

$$N_v = \max\left(N_{\min},\; \min\left(N_{\max},\; N_{\text{raw}}\right)\right), \qquad N_{\text{patch}} = m^2 \cdot N_v = 4 N_v$$

代入三个常见业务分辨率（设 $`N_{\min} = 64`$、$`N_{\max} = 1280`$）：

- **640×360 视频抽帧**：$`\lceil 640/28 \rceil \times \lceil 360/28 \rceil = 23 \times 13 = 299`$ 个视觉 token，对应 $`1{,}196`$ 个 ViT 原始 patch；8 帧共 2,392 个视觉 token。
- **1024×768 商品图与 UI 截图**：$`37 \times 28 = 1{,}036`$ 个视觉 token，对应 $`4{,}144`$ 个 ViT 原始 patch；3 图对比即超 3,100 token。
- **1280×720 高清文档截图**：$`46 \times 26 = 1{,}196`$ 个视觉 token，对应 $`4{,}784`$ 个 ViT 原始 patch。
- **1920×1080 整页报表**：原始网格 $`69 \times 39 = 2{,}691`$ 超过上限，按等比缩放压回 $`N_v \le 1{,}280`$ 个视觉 token（$`5{,}120`$ 个原始 patch）。

### 4.2 ViT 瞬时激活峰值与 `--mem-fraction-static` 安全上限

当单个调度步里同时送入 $`B_{\text{img}}`$ 张未缓存图像时，ViT 编码器需要同时驻留 QKV 投影输出、残差归一化张量、MLP 中间态激活（在 BF16 下按约 $`14 H_{\text{vit}} \cdot 2`$ 字节近似每 patch 峰值活张量）以及像素暂存区；若 ViT 采用非窗口全局自注意力（如 InternViT-6B），还需叠加额外的注意力工作区 $`A_{\text{attn}}`$。再计入变长动态分辨率下 PyTorch 显存分配器的碎片系数 $`\alpha_{\text{frag}} \approx 1.45`$，单步 ViT 瞬时激活峰值 $`M_{\text{vit\_burst}}`$ 估算为：

$$M_{\text{vit\_burst}} = \alpha_{\text{frag}} \cdot B_{\text{img}} \cdot N_{\text{patch}} \cdot \left(28 H_{\text{vit}} + 3 \cdot p^2 \cdot 4 + A_{\text{attn}}\right)$$

由此可以反推出一张显存为 $`M_{\text{GPU}}`$ 的卡在多模态负载下安全的静态显存占比上限：

$$f_{\text{static}}^{\max} = \min\left(0.88,\; \frac{M_{\text{GPU}} - M_{\text{cuda}} - M_{\text{llm\_act}} - M_{\text{vit\_burst}}}{M_{\text{GPU}}}\right)$$

其中 $`M_{\text{cuda}} \approx 1.5\text{ GiB}`$ 为 CUDA 上下文与通信库占用，$`M_{\text{llm\_act}} \approx 6.0\text{ GiB}`$ 为语言模型分块 Prefill 与 Decode CUDA Graph 工作区。四款代表性 VLM 在单批 16 张 1920×1080 图像下的完整算账结果（由 `sim_vlm_radix.py --scenario budget` 实算）汇总如下：

![16 张 1080p 图像可吃掉 10 GiB 瞬时显存并压低静态占比](assets/27-multimodal-vlm/fig-05.svg)

| 模型与卡型 | 单 token KV（KiB） | 16 张 1080p ViT 突发 | 推荐 `--mem-fraction-static` | 可用 KV 池（GiB） | KV 容量（token） | GDN 状态比 $`r(1\text{K})`$ 到 $`r(6\text{K})`$ |
|---|---|---|---|---|---|---|
| Qwen2.5-VL-7B（BF16，1×H100 80G） | 56.00 | 4.03 GiB | 0.86 | 52.06 | 974,736 | 全注意力模型 |
| Qwen3.8-27B Hybrid（FP8，1×H100 80G） | 64.00 | 3.66 GiB | 0.86 | 35.80 | 586,576 | 0.82 降至 0.14 |
| Qwen4-35B-A3B（FP8，1×H200 141G） | 20.31 | 3.66 GiB | 0.88 | 53.11 | 2,741,568 | 1.55 降至 0.26 |
| InternVL3-78B（BF16，TP4 H100 80G） | 80.00 | 10.04 GiB | 0.78 | 19.12 | 250,560 | 全注意力模型 |

表中有两个直接影响上线配置的数字差异：第一，InternVL3-78B 携带 6B 参数的非窗口 InternViT-6B（$`H_{\text{vit}} = 3200`$），16 张 1080p 图像一次性送进 ViT 就会吃掉 **10.04 GiB** 瞬时激活显存，若按纯文本习惯把 `--mem-fraction-static` 留在 0.88 到 0.90，留给动态激活的余量不到 8 GiB，上线第一波流量就会 OOM；必须下调到 **0.78** 左右，或者在调度层收紧单步图像上限。第二，Qwen4-35B-A3B 得益于 10 层 QSA 稀疏索引与 2 个 KV 头（仅 20.3125 KiB/tok，含 320 B FP8 Indexer），在 H200 141G 上即使留足 ViT 缓冲仍能装下超过 2.74M token 的 KV 池，容纳能力是同显存下传统稠密 VLM 的数倍。

### 4.3 视觉嵌入缓存与 KV 池的耦合算账

除了 KV 池之外，启用多模态视觉嵌入缓存（在投影器输出侧缓存每张图对应的 $`N_v \times H_{\text{llm}}`$ BF16 嵌入向量）还会占用另一笔显存。单张 1,280 token、LLM 隐藏维 4096 的图像嵌入占：

$$M_{\text{embed}}^{(1)} = 1280 \times 4096 \times 2\text{ B} = 10.0\text{ MiB}$$

缓存 128 张热点图像仅占 **1.25 GiB**，却远小于把同样 128 张图全量留在 KV 池里的代价（以 64 KiB/tok 计，128 张图需占 10.0 GiB KV）。这个 **8 倍的显存体积差**解释了为什么视觉嵌入缓存极具性价比：当显存池不足以长期留住几千张历史图的整层 KV，或者同一张商品主图被不同用户放进各自独立的系统提示词之后导致前缀失配时，花 1 到 2 GiB 保留视觉嵌入缓存，仍能直接省去最昂贵的 ViT 编码阶段。

### 4.4 混合 GDN 视觉模型的状态槽与 KV 双池联动

在 [SGL-24](./24-qwen38-27b-deploy.md) 和 [SGL-26](./26-qwen4-35b-a3b-deploy.md) 中，我们推导出混合 GDN + 全注意力模型的双池平衡配比公式：单条活跃请求占固定大小的 GDN 循环状态槽 $`M_{\text{state}}`$（Qwen3.8-27B 约 52.50 MiB，Qwen4-35B-A3B BF16 GDN 为 31.55 MiB），同时按序列长度 $`L`$ 占全注意力 KV $`L \cdot b_{\text{kv}}`$，理想的状态池与 KV 池显存比值为：

$$r(L) = \frac{M_{\text{state}}}{L \cdot b_{\text{kv}}}$$

一旦把这类原生多模态混合模型投入 VLM 业务，平均序列长度 $`L`$ 会因视觉 token 展开而剧烈右移：

- **纯文本短对话（$`L = 1{,}024`$）**：Qwen4-35B-A3B 的 $`r(1\text{K}) = 1.55`$，Qwen3.8-27B 的 $`r(1\text{K}) = 0.82`$，状态池需要占掉剩余双池空间的 45% 到 61%。
- **多图 VLM 推理（$`L = 6{,}144`$，如 4 张高清图加多轮追问）**：Qwen4-35B-A3B 的 $`r(6\text{K})`$ 骤降到 **0.26**，Qwen3.8-27B 的 $`r(6\text{K})`$ 骤降到 **0.14**，剩余双池显存里应该有 **79% 到 88%** 拨给全注意力 KV 池，只有 12% 到 21% 留给 GDN 状态槽。

如果线上同时承载纯文本短请求与多图 VLM 业务，且没有按实际平均长度校准 `--mamba-full-memory-ratio` 或 `--max-mamba-cache-size`，多图场景下就会看到大量 GDN 状态槽闲置，而全注意力 KV 池频频告急、疯狂触发 RadixCache 驱逐与请求回退（retract）。

> **本章收束**：VLM 的显存账必须在传统“权重 + KV”之外补上两项——单步 ViT 瞬时激活峰值与混合 GDN 状态比右移。算清这本账后，我们用离线 CPU 模拟器把缓存命中率与分块调度策略全部跑出真实数字。

---

## 第 5 章 离线 CPU 模拟器实算：缓存模式对比与混合分块权衡

本章配套代码 `27-multimodal-vlm/sim_vlm_radix.py` 用纯 Python 标准库完整实现了按页索引的 `MultimodalRadixCache`、内容哈希 `pad_value`、ViT 双账本与带原子图像预算的 `PrefillAdder`。下面四组输出全部来自实机 CPU 执行 `python3 sim_vlm_radix.py --scenario all` 的真实标准输出，零手工修改。

### 5.1 场景一：URL 轮换下的内容哈希前缀树验证

运行 `python3 sim_vlm_radix.py --scenario radix`，模拟同一张 1280×720 发票截图先后通过两个不同签名的 CDN URL（`sig=1` 与 `sig=2`）进入 `page_size=16` 的 RadixCache，随后再进入另一张内容不同的发票截图 B：

```text
=== Scenario 1: Multimodal RadixCache Content-Hash Demo ===
Image A (1280x720) visual tokens: 1196, pad_value: -1478472424498202918
Req 1 (Image A, sig=1): matched=0, inserted=1376, cached_total=1376
Req 2 (Image A, sig=2, rotated URL): matched=1312 (text=129, image=1183)
Req 3 (Image B, different content): matched=128 (text=128, image=0)
```

读懂这三行数字里的两个工程细节：第一，请求 2 虽然换了 URL 签名，但像素内容算出的 `pad_value` 完全相同，因此命中了 1,312 个前缀 token（128 个系统提示 + 1 个 `<|vision_start|>` + 1,183 个图像 A 视觉 token，正好按 `page_size=16` 向下对齐到 82 页）；第二，请求 3 同样在位置 128 带着 `<|vision_start|>`，但第 9 页的完整元组不同，因此精准止步于第 128 个系统提示 token（`image=0`），彻底杜绝跨图 KV 串味。

### 5.2 场景二：三种缓存模式在三类视觉业务下的端到端对比

运行 `python3 sim_vlm_radix.py --scenario workload`，在统一 120K KV 池（`page_size=16`）下回放三类典型业务流量：

- **多轮看图追问（`multi_turn_vqa`）**：20 个会话各追问 5 轮（共 100 条请求），第 0 轮上传 1 张 1280×720 截图，后续 4 轮在图像后追加问答历史，50% 轮次模拟签名 URL 轮换。
- **多图锚点对比（`multi_image_compare`）**：12 组商品或界面目录各发 8 条请求（共 96 条请求），每条包含 2 张共享锚点图（1024×768）加 1 张变动候选图，50% 请求将锚点图封装为带请求号的 base64 数据 URI。
- **视频关键帧滑窗（`video_frame_window`）**：10 段视频各发 8 条追问（共 80 条请求），每条含 6 帧共享关键帧前缀加 2 帧新抽尾帧（640×360），40% 轮次刷新帧 URL 时间戳。

真实输出表格如下：

```text
=== Scenario 4: End-to-End VLM Cache Comparison (120K KV Pool, page=16) ===
Workload             | Mode                | Prefix Hit | Visual Hit | ViT Saved |  Mean TTFT |   p95 TTFT
----------------------------------------------------------------------------------------------------------
multi_turn_vqa       | no_cache            |       0.0% |       0.0% |      0.0% |     35.1ms |     38.0ms
multi_turn_vqa       | url_cache           |      45.7% |      46.0% |     46.0% |     19.2ms |     36.8ms
multi_turn_vqa       | radix_content_hash  |      77.1% |      80.0% |     80.0% |     11.1ms |     31.0ms
multi_image_compare  | no_cache            |       0.0% |       0.0% |      0.0% |     81.2ms |     81.2ms
multi_image_compare  | url_cache           |      27.1% |      24.9% |     12.5% |     66.6ms |     80.0ms
multi_image_compare  | radix_content_hash  |      58.2% |      58.0% |     29.2% |     52.4ms |     80.0ms
video_frame_window   | no_cache            |       0.0% |       0.0% |      0.0% |     86.9ms |     86.9ms
video_frame_window   | url_cache           |      39.3% |      37.2% |     31.2% |     57.9ms |     85.7ms
video_frame_window   | radix_content_hash  |      65.2% |      65.1% |     54.7% |     55.4ms |     85.7ms
```

![三类视觉业务里内容哈希比纯 URL 缓存再提 27 到 34 个百分点](assets/27-multimodal-vlm/fig-06.svg)

这张表暴露出三个非常值得记住的实战结论：

1. **内容哈希比纯 URL 缓存稳定高出 27 到 34 个百分点**：在多轮看图追问中，5 轮会话的理论视觉命中上限是 $`4/5 = 80.0\%`$，Radix 内容哈希直接打到 **80.0%**，把平均 TTFT 从 35.1 ms 压到 **11.1 ms**（降低 68.4%）；纯 URL 缓存因 50% 签名轮换直接腰斩到 46.0%。在多图锚点对比与视频滑窗中，内容哈希的视觉命中率分别比 URL 缓存高出 33.1 和 27.9 个百分点。
2. **多图对比里出现了典型的“页边界截断”现象**：仔细看 `multi_image_compare` 一行，Radix 内容哈希的视觉 token KV 命中率高达 **58.0%**，可 `ViT Saved`（整图免编码率）却只有 **29.2%**，刚好少了一半。原因正是第 2 章提到的页对齐效应：两张 1024×768 锚点图加上边界标记后结束在第 2,204 个 token，它无法被 `page_size=16` 整除（$`2204 = 137 \times 16 + 12`$），因此第二张锚点图末尾的 11 个视觉 token 与第三张变动候选图的前 4 个 token 挤在同一个第 138 页里。候选图一变，整页失配，导致第二张锚点图虽然命中了 98.9% 的 KV，却因最后 11 个 token 缺失而被迫重跑 ViT！在配套单测 `test_page_size_1_eliminates_boundary_page_loss` 中，把 `page_size` 改回 1 后，同一负载的 ViT 免编码率立刻跃升至 58.3% 以上。这也是为什么当生产环境强制启用 `page_size=16` 或 `page_size=64`（Qwen4 QSA）时，务必同步评估视觉嵌入缓存或把多图之间的分隔文本填充到页边界。
3. **内容哈希无法替你省掉 CPU 图像解码时间**：观察 `video_frame_window` 一行，内容哈希的视觉命中率比 URL 缓存高 27.9 个百分点，可平均 TTFT 只快了 2.5 ms（55.4 ms 对 57.9 ms）。原因很诚实：URL 缓存命中时连图像文件都不必下载解码，而纯像素内容哈希必须在 `TokenizerManager` 里把 8 帧图像全部拉下来解码算完哈希，才能确认命中（8 帧 × 4.2 ms = 33.6 ms CPU 解码开销成了新的下界）。工程上的完整解法是**双层键并用**：先对不可变对象存储键（如内容寻址的 ETag 或客户端预传的 SHA-256）做前置短路跳过解码，未命中再回退像素级内容哈希。

### 5.3 场景三：混合分块 `PrefillAdder` 的视觉预算权衡

运行 `python3 sim_vlm_radix.py --scenario chunk`，在 60 条混合请求（33% 为 4 到 8 图多模态请求、67% 为纯文本请求，均解码 36 步）下对比四档分块与单步图像上限配置：

```text
=== Scenario 3: Mixed-Chunked PrefillAdder with ViT Image Budget ===
Policy                             |  ITL p50 |  ITL p99 | VLM TTFT p50 | VLM TTFT p95 | Txt TTFT p50 |  Peak ViT
-----------------------------------------------------------------------------------------------------------------
Unchunked (-1, no ViT cap)         |   17.4ms |  242.2ms |      198.9ms |      260.2ms |      133.0ms |    1.79 G
Chunk 8192, ViT cap 4              |   17.4ms |  150.4ms |      241.8ms |      308.3ms |      128.1ms |    0.89 G
Chunk 4096, ViT cap 2 (Balanced)   |   67.9ms |   84.3ms |      297.4ms |      413.9ms |      156.0ms |    0.45 G
Chunk 2048, ViT cap 1 (ITL-first)  |   47.4ms |   48.8ms |      696.3ms |     1131.8ms |      112.4ms |    0.22 G
```

这四行把多模态混合调度的帕累托前沿画得一清二楚：

- **不分块（设为 -1）**：VLM 单请求 TTFT 最短（P50 198.9 ms），可解码 ITL P99 飙到 **242.2 ms**，峰值 ViT 瞬时显存达到 1.79 GiB，线上流式输出肉眼可见地卡顿。
- **均衡档（Chunk 4096，单步限 2 图）**：ITL P99 骤降 65.2% 到 **84.3 ms**，峰值 ViT 显存压到 **0.45 GiB**（降幅 74.9%），VLM TTFT P50 保持在 297.4 ms 的可接受区间，适合图文混跑的通用在线服务。
- **极致平滑档（Chunk 2048，单步限 1 图）**：ITL P99 进一步压进 **48.8 ms**，且纯文本 TTFT P50 反而降到 112.4 ms（不再被多图大包堵在队头），但 8 图 VLM 请求要拆成 8 步才能出首字，VLM TTFT P95 被拉长到 1,131.8 ms，只适合文本交互延迟绝对优先、视觉属于次要旁路的集群。

> **本章收束**：模拟器数据给出了两把量尺——前缀复用靠“不可变内容指纹 + 页边界感知”把视觉命中推上 65% 到 80%，并发解码平滑靠“分块 4096 + 单步限 2 图”把 ITL P99 压低 65%。下一章把这些结论落成可直接复制的参数模板与排障表。

---

## 第 6 章 调参、排障与上线核对清单

### 6.1 生产起步参数模板

以单卡 H100 80G 部署 Qwen3.8-27B 多模态服务、或单卡 H200 141G 部署 Qwen4-35B-A3B 多模态服务为例，给出兼顾 ViT 显存余量、前缀复用与解码平滑度的起步命令（按自身卡型对照第 4 章表格微调 `--mem-fraction-static`）：

```bash
sglang serve \
  --model-path Qwen/Qwen3.8-27B-FP8 \
  --trust-remote-code \
  --tp 1 \
  --mem-fraction-static 0.84 \
  --chunked-prefill-size 4096 \
  --max-prefill-tokens 8192 \
  --mm-attention-backend fa3 \
  --schedule-policy lpm \
  --host 0.0.0.0 --port 30000
```

四个核心旋钮的调整顺序如下：

1. **`--mem-fraction-static`（先保不 OOM）**：纯文本常用 0.88 到 0.90；接入 27 层窗口 ViT（Qwen 系列）先降到 0.84 到 0.86，接入 6B 非窗口 ViT（InternVL3 系列）先降到 0.76 到 0.80。确认高峰多图并发压测 30 分钟无显存告警后，再按 0.02 步长谨慎回升。
2. **`--chunked-prefill-size` 与 `--max-prefill-tokens`（再控 ITL 与 TTFT）**：必须保证 `--chunked-prefill-size` 大于单张最高允许分辨率的视觉 token 数（典型设 4096），避免单图因预算不足阻塞队列；`--max-prefill-tokens` 控在 8192 到 16384 之间，防止突发多图请求在同一调度步里堆出过高的 ViT 瞬时显存。
3. **`--mm-attention-backend`（压榨 ViT 算力）**：Hopper 与 Blackwell 显卡显式指定 `fa3`，避免动态分辨率变长视觉批次退化到慢速回退内核；Ampere 卡使用 `triton_attn` 或默认稳定后端。
4. **混合 GDN 视觉模型额外核对状态池**：部署 Qwen3.8-27B 或 Qwen4-35B-A3B 且以 4 图以上长视觉上下文为主时，用 `--mamba-ssm-dtype bfloat16` 压低单槽体积，观察启动日志里全注意力 KV 容量与状态槽上限是否匹配业务平均长度（参考 4.4 节 $`r(6\text{K}) \approx 0.14\text{ 到 }0.26`$）。

### 6.2 高频线上故障排障表

| 线上现象 | 优先排查指标与日志 | 根因判断 | 处置动作 |
|---|---|---|---|
| GPU 利用率低于 30%，KV 池空闲，但 TTFT P99 飙到数秒 | 检查 `TokenizerManager` 所在容器 CPU 核利用率与 PIL 解码耗时 | 多图或视频抽帧的 CPU 图像解码、缩放与哈希把预处理进程推至满载 | 扩容容器 CPU 核数，提高图像预处理并发线程；客户端缩图至业务所需最大分辨率再上传；对不变图用内容 ETag 短路重复解码 |
| 启动成功，文本请求正常，一进多图或高清图请求就报 `CUDA out of memory` | 对照启动日志的 `max_total_num_tokens` 与出事步的图像总数和分辨率 | `--mem-fraction-static` 留给 ViT 激活和 PyTorch 分配器碎片的余量不足 | 下调 `--mem-fraction-static`（每次降 0.04），同时收紧 `--max-prefill-tokens` 与业务侧 `max_pixels` 上限 |
| 多轮看图追问缓存命中率接近 0%，每轮都重跑 ViT | 核对网关是否改写图像编码，或检查模型 `page_size` 与多图边界位置 | 客户端每轮重压缩 JPEG 导致像素字节变化，破坏内容哈希；或者多图系统提示变动使前缀偏移 | 客户端多轮追问透传原始图像字节或固定编码，不要每轮重新有损压缩；固定系统提示在前、图像在中间、动态追问在末尾 |
| 图文混跑时文本流式输出周期性卡顿 200 ms 以上 | 抓取 `ITL P99` 与单步 prefill 图像张数关联曲线 | 分块过大或未限单步 ViT 图像数，大包多图把同批解码堵死 | 将 `--chunked-prefill-size` 从 8192 或 -1 收紧至 4096；重度图文隔离业务直接把多模态与纯文本拆成独立实例池 |
| 多图对比场景 KV 命中率超 50%，可 GPU ViT 耗时几乎没降 | 核对 `page_size`（16 或 64）与每张锚点图末尾的 token 偏移位置 | 共享锚点图末尾与变动候选图共占同一页，页失配迫使整图重跑 ViT | 开启视觉嵌入缓存，或在业务提示模板里把高频共享锚点图放在前缀最靠前位置 |

### 6.3 上线前核对清单

- **图像尺寸封顶**：在网关或客户端显式限制输入图像最大像素面积（`max_pixels`），禁止未经缩放的 4K 原图直接打穿 ViT 激活预算。
- **静态显存留足余量**：按“单步最大并发图像数 × 最大单图 patch 数”代入第 4 章公式核算出 $`M_{\text{vit\_burst}}`$，确认 `--mem-fraction-static` 留出至少 1.5 倍突发安全垫，并在压测环境中用满配多图请求跑通 30 分钟无 OOM。
- **CPU 核配比达标**：为每张服务 VLM 的 GPU 配备充足的宿主机 CPU 核心与内存带宽，验证并发图像解码不会成为 `TokenizerManager` 瓶颈。
- **前缀排列规范**：统一客户端 prompt 拼装顺序——先放静态系统提示，再放跨轮共享图像，接着追加历史对话，最后接当前追问，确保共享图像始终贴近前缀根部且多轮传递不触发有损重压缩。
- **分块与隔离决策**：混合服务验证 `ITL P99` 满足 SLO；若多图大包频繁突破文本延迟红线，果断按流量类型拆池，不要试图用一套极小分块同时惩罚 VLM 首字体验。

### 6.4 诚实清单与参考文献

- **离线仿真与真实 GPU 口径声明**：第 4 章的 ViT 瞬时激活峰值与第 5 章的三类业务 TTFT、ITL 数值全部由 `27-multimodal-vlm/sim_vlm_radix.py` 基于 H100 FP8 硬件耗时参数与公开模型几何离线仿真得出，用于展示机制因果与相对权衡，上线前须在目标卡型和真实图片分布上复测校准。
- **边界条件说明**：内容哈希依赖图像字节一致性，若上游业务在每轮请求中对同一张图执行不同质量因子的 JPEG 重压缩，像素值变化会导致哈希失配，需在应用层保留原始字节或引入感知哈希之前自行权衡精度风险。

**参考文献**

- [[1]](https://arxiv.org/abs/2312.07104) Zheng L, et al. SGLang: Efficient Execution of Structured Language Model Programs. NeurIPS (2024)
- [[2]](https://github.com/sgl-project/sglang/blob/13e05b5/python/sglang/srt/managers/mm_utils.py) SGLang 源码（提交 `13e05b5`）— `python/sglang/srt/managers/mm_utils.py`
- [[3]](https://github.com/sgl-project/sglang/blob/13e05b5/python/sglang/srt/mem_cache/radix_cache.py) SGLang 源码（提交 `13e05b5`）— `python/sglang/srt/mem_cache/radix_cache.py`
- [[4]](https://github.com/sgl-project/sglang/tree/13e05b5/python/sglang/srt/managers/schedule_policies) SGLang 源码（提交 `13e05b5`）— `python/sglang/srt/managers/schedule_policies/`
- [[5]](https://docs.sglang.io/docs/supported-models/multimodal_language_models) SGLang 官方文档 — Multimodal Language Models
- [[6]](https://docs.vllm.ai/en/latest/design/prefix_caching.html) vLLM V1 设计文档 — Automatic Prefix Caching 与多模态编码器缓存

---

[在 Colab 里跑本章 CPU 练习](https://colab.research.google.com/github/zyaochen/zero-to-sglang/blob/main/colab/27-multimodal-vlm.ipynb) · [上一章](./26-qwen4-35b-a3b-deploy.md) · [下一章](./28-agentic-serving-router.md) · [目录](./README.md)
