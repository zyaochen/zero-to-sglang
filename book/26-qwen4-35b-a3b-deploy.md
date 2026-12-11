# SGL-26｜实战｜Qwen4-35B-A3B：源码热路径、三级权重外移与 DFlash2 投机部署

> **主张（一句话结论）**：在 SGLang 主干 `13e05b5`（发行版 `v1.0.0`、`lmsysorg/sglang:qwen4` 镜像及 Day-0 PR `#55182`）上部署 105.84 GiB 的 Qwen4-35B-A3B，第一判断不是先调并行度，而是按单卡显存容量把“GPU 主干权重 + 20.48B PLE n-gram 表 + 256 个路由专家”切到正确层级（96 GB 卡全留 GPU，32 GB RTX 5090 只卸 PLE 到主机 RAM，128 GB DGX Spark BF16 走 `file` mmap 限 8 GiB RSS，16 GB 实验性分页每层常驻 32/256 专家保住 decode CUDA Graph）；第二判断是接受 SGLang“BF16 主 KV（20 KiB/tok）+ FP8 Indexer（320 B/tok，强制 `page_size=64`）+ BF16 GDN 状态（31.55 MiB/槽）”的组合，并按吞吐与显存余量在内置 MTP（NEXTN 3/1/4）与外挂块扩散 DFlash2（`block_size=8` + 块校验）之间择一落地。
>
> **阅读地图**：第 1 章从 Hugging Face safetensors 文件头实测字节出发，拆开 11 个权重模块，并与 Qwen3.8-27B、Qwen3.5-35B-A3B 以及 vLLM `6f7845a` 逐项对照四处工程分叉；第 2 章走读 SGLang `qwen4_exp` 四份核心源码，讲清启动强配钩子、异步 PLE 预取、`alt_stream` QSA 重叠与四路 HC 多流 MTP 融合；第 3 章按 SGL-24 的双池平衡方法核算 31.55 MiB 状态单槽与 20.3125 KiB/tok KV 单价，给出 2K 到 1M 的完整平衡配比与长上下文分流边界；第 4 章覆盖 B300/B200/H200、RTX PRO 6000、DGX Spark、RTX 5090 与 16 GB 实验性分页专家的 16 组算账、可复制命令及 Cookbook 实测拆解；第 5 章深入比较内置 MTP 与外挂 DFlash2、Marlin W4A16 与 `flashinfer_cutlass` W4A4 的选型分水岭；第 6 章给出 AMD MI350X/MI355X、真武 PPU（M890/810E）与华为昇腾 NPU（A5/A3）三平台异构配方；第 7 章展开原生 `Qwen4Tokenizer`、`qwen4` 思考解析器、原生 XML 严格工具调用（XGrammar）与官方两套采样参数；第 8 章提供离线规划、启动日志 7 行必查清单与 7 类高频故障排障表；第 9 章列出诚实清单、参考文献与修订记录。
>
> **配套代码**：[26-qwen4-35b-a3b-deploy](../26-qwen4-35b-a3b-deploy)（含 `plan.py`、`test_plan.py`、`smoke.py`、`bench.sh`） · [Colab Notebook](../colab/26-qwen4-35b-a3b-deploy.ipynb)

---

# 第 1 章 · 模型拆账与引擎分叉：把 105.84 GiB 切开，看清 SGLang 和 vLLM 的四处取舍

在 SGL-24 里我们拆过 Qwen3.8-27B 与 Qwen3.5-35B-A3B 的混合注意力显存账，但把同一个算账习惯直接搬到 Qwen4-35B-A3B（`Qwen/Qwen4-35B-A3B`，提交 `c93e56b887`，2026-12-03 发布）上，第一步就会踩空。型号名同样带 `35B-A3B`，可它的 BF16 磁盘体积不是 70 GiB 左右，而是 **105.84 GiB（113.65 GB）**——多出来的 **38.15 GiB** 来自挂在第 2 层之前的 20.48B 参数 **PLE（Per-Layer / n-gram embedding）表**，不进核心计算，却决定一张 32 GB 或 96 GB 显卡到底能不能把它装下 [[1]](https://huggingface.co/Qwen/Qwen4-35B-A3B)。

## 1.1 架构几何与三代 Qwen 混合模型横向对照

先把 `config.json`（提交 `c93e56b887`）里的几何参数和前两代同系混合模型摆到同一张表里，省得后面每一章的公式和数字来回查。

| 维度 | Qwen3.8-27B（SGL-24） | Qwen3.5-35B-A3B（SGL-24） | Qwen4-35B-A3B（本章） | 对 SGLang 部署的直接影响 |
|---|---|---|---|---|
| 架构类型 | 稠密 27B | MoE 35B / 3B 激活 | MoE 35B / ~3B 激活 + 20.48B PLE | 权重分成“GPU 主干”和“可卸载 PLE”两块 |
| 总层数与排布 | 64 层（48 GDN + 16 全注意） | 40 层（30 GDN + 10 全注意） | 40 层（30 GDN + 10 QSA，3:1 交替） | GDN 层数与 3.5 同为 30，但全注意换成了 QSA 稀疏索引 |
| 隐藏维与残差流 | `H = 5120`（单流） | `H = 2048`（单流） | `H = 2048`，**`hc_count = 4`（8192 四路 HC）** | 残差主干与 PLE 卷积通道均为 `4 × 2048 = 8192` |
| 全注意力头型 | GQA `24Q / 4KV`，`D = 256` | GQA `16Q / 2KV`，`D = 256` | QSA `16Q / 2KV`，`D = 256` + Indexer `1KV × 128` | BF16 主 KV `20 KiB/tok`，另加 FP8 压缩 Indexer `320 B/tok` |
| QSA 稀疏参数 | 无 | 无 | `indexer_budget = 2048`，`compress_ratio = 4` | 压缩寻址 `full_slot // 4`，强制 `--page-size 64` |
| GDN 几何 | `16K / 48V`，`D = 128`，`conv_k = 4` | `16K / 32V`，`D = 128`，`conv_k = 4` | `16K / 32V`，`D = 128`，`conv_k = 4`（`conv_dim = 8192`） | 30 层 SSM 在 BF16 下 30.00 MiB，FP32 下 60.00 MiB |
| PLE n-gram 与短卷积 | 无 | 无 | 词表 10,000,000 × 2048（仅第 2 层注入），`ngram = 3`，`conv_k = 4` | 额外引入 1 层扩张短卷积状态（`dilation = 3`，`state_len = 9`，144 KiB） |
| MoE 专家规格 | 无 | 256 路由（top-8）+ 1 共享 | 256 路由（top-8，中间维 512）+ 1 共享（中间维 512） | 每层 256 专家可整层分页，32 常驻恰好接住 NEXTN 4 位置校验 |
| 视觉塔与 MTP | 27 层 ViT + 1 层 MTP | 27 层 ViT + 1 层 MTP | 27 层 ViT + 1 层全注意 MTP（`hc_count = 4`） | 内置 MTP 免费复用；SGLang 另支持外挂块扩散 DFlash2 |
| 原生上下文 | 262,144 | 262,144 | **1,048,576（1M）** | SGLang 默认 BF16 主 KV，1M 单条即占 20.31 GiB |

对比下来有两个核心变化决定整篇 SGL-26 的调参逻辑。第一，**总参数虽然写着 35B，可检查点实际扛着一份 20.48B 的静态查表层（PLE）**：每一条 token 只按 `(t-2, t-1, t)` 三元组哈希查一次表，查完通过门控加进第 2 层的四路 Hyper-Connections 隐状态里，计算量小到可以忽略，显存占位却高达 38.15 GiB（BF16）或 19.07 GiB（FP8）。第二，**10 层全注意力不再是普通 GQA，而是带 4:1 压缩索引器的 QSA（Qwen Sparse Attention）**：长序列下每层只从压缩 Indexer 里挑出 top-2048 块去算注意力，算力随长度封顶，但在 SGLang 里它带来了两个结构性约束——全引擎强锁 `page_size = 64`，且 FP8 Indexer 仅在 Hopper（SM90）和 Blackwell（SM100/SM120）上放行。

## 1.2 11 模块 safetensors 精确拆账（BF16 / FP8 / NVFP4）

为了不靠“大约多少 GB”拍脑袋，2026-12-11 我们直接读取了 Hugging Face 上三个公开仓库（`Qwen/Qwen4-35B-A3B`、`Qwen/Qwen4-35B-A3B-FP8`、`RadixArk/Qwen4-35B-A3B-NVFP4`）全部 safetensors 分片的文件头并按模块累加真实字节 [[1]](https://huggingface.co/Qwen/Qwen4-35B-A3B) [[2]](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) [[3]](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4)。下表按模块列出每个仓库的字节拆解：

| 权重模块 | `Qwen/Qwen4-35B-A3B` (BF16) | `Qwen/Qwen4-35B-A3B-FP8` | `RadixArk/Qwen4-35B-A3B-NVFP4` | 驻留位置与量化说明 |
|---|---|---|---|---|
| 1. `moe_experts`（40 层 × 256 路由专家） | 64.42 GB | 32.21 GB（FP8） | ~18.92 GB（NVFP4 + 缩放因子） | GPU 主干绝对大头；16 GB 实验性方案按层分页外移 |
| 2. `gdn_linear_attn`（30 层 GDN 投影与卷积） | 2.13 GB | 2.13 GB（保持 BF16） | 保持 BF16 | 数值敏感，三个仓库均未降到 FP4 |
| 3. `mtp`（1 层全注意 MTP 投机头） | 1.72 GB | 0.91 GB（专家 FP8） | 混合精度 | 内置 NEXTN 投机直接复用，不额外部署草稿模型 |
| 4. `moe_shared_router`（40 层共享专家 + 路由门） | 1.07 GB | 1.07 GB（保持 BF16） | 保持 BF16 | 16 GB 分页方案中需加 `--disable-shared-experts-fusion` |
| 5. `vision`（27 层多模态视觉编码器） | 0.87 GB | 0.87 GB（保持 BF16） | 保持 BF16 | 默认加载；昇腾 A5 配方通过 `language_model_only` 裁剪 |
| 6. `embed_tokens` + `lm_head`（主词表与输出头） | 1.02 GB | 1.02 GB（保持 BF16） | 保持 BF16 | 常驻 GPU；TP 下按词表切分 |
| 7. `qsa_attn`（10 层 QSA 主 QKV/O 投影） | 0.67 GB | 0.67 GB（保持 BF16） | 保持 BF16 | 含 3D 门控输出视图，配合 `fused_sigmoid_mul` |
| 8. `ple_proj_conv`（第 2 层 PLE 投影与短卷积） | 0.45 GB | 0.45 GB（保持 BF16） | 保持 BF16 | 留在 GPU；仅 `ngram_ple_embed` 查表层可卸载 |
| 9. `qsa_indexer`（10 层 QSA 索引投影） | 0.24 GB | 0.24 GB（保持 BF16） | 保持 BF16 | 权重小；缓存通过 `--qsa-indexer-dtype fp8_e4m3` 压成 FP8 |
| 10. `hc_and_norms`（40 层 HC 混合矩阵 + RMSNorm） | 0.10 GB | 0.10 GB（保持 BF16） | 保持 BF16 | 体积很小，由 `prewarm_fused_hc()` 预热融合算子 |
| **GPU 主干小计（不含 PLE 表）** | **72.69 GB（67.69 GiB）** | **39.68 GB（36.95 GiB）** | **26.38 GB（24.57 GiB）** | 除 16 GB 分页外，这 10 项始终驻留 GPU |
| 11. `ngram_ple_embed`（20.48B n-gram 查表） | **40.96 GB（38.15 GiB）** | **20.48 GB（19.07 GiB，FP8）** | **20.48 GB（19.07 GiB，FP8）** | 可留 GPU、卸到主机 pinned RAM 或 mmap 磁盘文件 |
| **检查点总大小** | **113.65 GB（105.84 GiB）** | **60.16 GB（56.03 GiB）** | **46.86 GB（43.64 GiB）** | Cookbook 约数：BF16 ~106 GiB / FP8 ~56 GiB / NVFP4 ~44 GiB |

这里有两笔细账在动手部署前必须看透。第一，**`Qwen/Qwen4-35B-A3B-FP8` 并不是全模型 FP8**，只有 `moe_experts`、`mtp` 内路由专家和 `ngram_ple_embed` 三处压到了 FP8，其余约 7.4 GB 的注意力、GDN、共享专家、视觉与词表全留 BF16，所以它从 113.65 GB 降到 60.16 GB（比例 52.9%），而不是整半。第二，**`RadixArk/Qwen4-35B-A3B-NVFP4` 的 PLE 表同样是 FP8（19.07 GiB）而非 FP4**，真正被压到 NVFP4 的只有路由专家，使 GPU 主干从 36.95 GiB 降到 **24.57 GiB**——正好比 32 GB RTX 5090 的可用显存小 4–5 GiB，这正是 5090 能把全部 256 个专家留 GPU、仅卸 PLE 的物理前提。

## 1.3 SGLang 与 vLLM 的四处核心分叉及路由原则

把同一个 Qwen4-35B-A3B 放进 SGLang（主干 `13e05b5`，`v1.0.0` / `lmsysorg/sglang:qwen4`）与 vLLM（主干 `6f7845a`，`0.36` nightly / `vllm/vllm-openai:qwen4`），两套引擎在四个底层决策上完全分道扬镳 [[4]](https://github.com/sgl-project/sglang/blob/13e05b5/python/sglang/srt/arg_groups/model_overrides/qwen4_exp.py) [[5]](https://github.com/sgl-project/sglang/blob/13e05b5/docs/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.mdx) [[6]](https://github.com/vllm-project/recipes/blob/main/models/Qwen/Qwen4-35B-A3B.yaml)。

![SGLang 与 vLLM 跑 Qwen4-35B-A3B 的四处关键分叉](assets/26-qwen4-35b-a3b-deploy/fig-01.svg)

| 工程维度 | SGLang（`13e05b5`） | vLLM（`6f7845a`） | 对线上选型的直接含义 |
|---|---|---|---|
| 主 KV Cache 精度 | **保持 BF16（20 KiB/tok）** | **原生 NVFP4（5.625 KiB/tok，压缩 3.556 倍）** | 单卡并发多条 256K–1M 超长序列，优先走 vLLM；中短上下文与高并发走 SGLang |
| QSA Indexer 与页粒度 | `--qsa-indexer-dtype fp8_e4m3`（320 B/tok），**强制 `page_size=64`** | FP8 压缩 Indexer（320 B/tok）+ 环形原始尾缓冲 | SGLang 的 RadixCache 复用与分配粒度被锁在 64 token |
| GDN 循环状态精度 | Cookbook 全线 **`--mamba-ssm-dtype bfloat16`（31.55 MiB/槽）** | 默认 `float32`（61.55 MiB/槽），可选对齐模式 | SGLang 每条并发请求省 30 MiB 状态池，高并发短请求优势明显 |
| PLE n-gram 表放置 | **CUDA+BF16 自动卸；FP8/NVFP4 默认留 GPU**，按卡显式开关，支持 `pinned` 与 `file`（8 GiB RSS 上限） | 默认全卸 pinned host RAM（UVA），支持 SharedHost（DP 共享）/ DiskOffload | 96 GB 以上显卡，SGLang 把 FP8/NVFP4 的 PLE 留 GPU 避开 PCIe 往返；32 GB 卡显式卸主机 |
| 投机解码路线 | 内置 **NEXTN 3/1/4** 与外挂块扩散 **DFlash2（block 8 + 块校验）** | 内置 MTP `k=3` + `index_share_for_mtp_iteration` | 追求 300+ tok/s 单流或 1,700+ tok/s 并发吞吐时，SGLang + DFlash2 独有 |
| 极低显存落地方案 | **16 GB 实验性分页专家**（`--enable-paged-experts`，32/256 常驻）+ 32 GB 5090 完整 recipe | 最低官方配方为 96 GB PRO 6000 / 128 GB DGX Spark | 消费卡（32 GB RTX 5090）与实验性 16 GB 路线集中在 SGLang |

这里给一条不绕弯的路由规则：**如果你的流量是 128K–1M 的超长上下文并发，SGLang 的 20 KiB/tok BF16 主 KV 会比 vLLM 的 5.625 KiB/tok NVFP4 主 KV 多吃 3.5 倍显存，直接路由给 vLLM；如果你的流量是 2K–64K 的对话、代码生成、Agent 工具调用，或者手里是 32 GB RTX 5090 / 96 GB RTX PRO 6000 想靠 NVFP4 + DFlash2 拉满吞吐，SGLang 就是主战场。**

> **回到主线**：把 105.84 GiB 拆成 GPU 主干与可外移的 PLE 表之后，SGLang 走的是“BF16 主 KV + BF16 GDN 状态 + 分层 PLE/专家外移 + DFlash2 块扩散”路线，它的主战场是 32 GB 到 288 GB 显卡的中短上下文与高并发吞吐，而不是硬扛单卡多条 1M 长上下文。

---

# 第 2 章 · SGLang 源码走读：`qwen4_exp.py` 的四道热路径与启动覆盖钩子

上线排障之所以查半天，往往是因为只看命令行参数，没看过引擎在加载和前向时到底替你改了什么。SGLang `13e05b5` 对 Qwen4-35B-A3B 的全部特化集中在四个文件：`arg_groups/model_overrides/qwen4_exp.py`（启动期强制覆盖）、`configs/qwen4_exp.py`（配置几何映射）、`models/qwen4_exp.py`（主干模型、PLE 卸载、QSA 重叠与 Breakable CUDA Graph）以及 `models/qwen4_exp_mtp.py`（四路 HC 多流 MTP 草稿头） [[4]](https://github.com/sgl-project/sglang/blob/13e05b5/python/sglang/srt/arg_groups/model_overrides/qwen4_exp.py) [[7]](https://github.com/sgl-project/sglang/blob/13e05b5/python/sglang/srt/models/qwen4_exp.py) [[8]](https://github.com/sgl-project/sglang/blob/13e05b5/python/sglang/srt/models/qwen4_exp_mtp.py) [[9]](https://github.com/sgl-project/sglang/blob/13e05b5/python/sglang/srt/configs/qwen4_exp.py)。

![SGLang qwen4_exp 热路径：启动强配、异步 PLE 与多流 MTP](assets/26-qwen4-35b-a3b-deploy/fig-05.svg)

## 2.1 启动覆盖钩子：`model_overrides/qwen4_exp.py` 的 6 条硬规则

在模型权重真正进入显存之前，SGLang 的参数解析管线会按架构名 `@_register_for("Qwen4ExpForConditionalGeneration")` 调用 `_qwen4_exp_overrides()`（仅 100 行代码，每一条都是线上踩坑的直接来源） [[4]](https://github.com/sgl-project/sglang/blob/13e05b5/python/sglang/srt/arg_groups/model_overrides/qwen4_exp.py)：

1. **PD 分离 + MORI 传输禁 `pp_size > 1`（L28–37）**：如果启用了预填充/解码分离且传输后端是 `mori`，同时传了 `--pp-size > 1`，启动期直接抛 `ValueError`。原因是 MORI 尚未跨流水线阶段同步全局 QSA 压缩状态描述符。
2. **明确禁用 `--enable-unified-memory`（L38–39）**：哪怕在 DGX Spark 这种硬件统一内存机器上，也**不能**传 `--enable-unified-memory`，直接抛 `ValueError`；DGX Spark 的正确做法是用 `--ple-offload-backend file` 或压低 `--mem-fraction-static`。
3. **PLE 卸载默认策略（L42–48）**：当用户既没传 `--ple-offload-embedding` 也没传 `--no-ple-offload-embedding`（即 `cfg.ple_offload_embedding is None`）时，引擎按 `get_platform().is_cuda and model_config.dtype == torch.bfloat16` 自动赋值。换句话说，**在 CUDA 上跑 BF16 会静默把 38.15 GiB PLE 卸到主机 RAM**，而在 CUDA 上跑 FP8 或 NVFP4 默认会把 19.07 GiB PLE 留在 GPU！如果主机内存小于 48 GiB 却跑 BF16，或者 32 GB 5090 跑 NVFP4 忘了加 `--ple-offload-embedding`，就会分别在主机 OOM 或显存 OOM。
4. **密集版禁 `--enable-layernorm-sp`，MoE 自动清理 `moe_dense_tp_size=1`（L50–54）**：保证 MoE 路由层与非路由层并行切分不打架。
5. **SM100（B200/B300/GB300）默认注意力后端判定（L56–70）**：若未手动指定 `--attention-backend`，在 SM100 上先默认 `triton`；仅当底层默认是 `trtllm_mha` 且并非“无 Mamba extra-buffer + 开 RadixCache + 无投机”的冲突组合时，才切换为 `trtllm_mha`。
6. **FP8 Indexer 硬件白名单与强制 `page_size=64`（L76–98）**：
   - `--qsa-indexer-dtype fp8_e4m3` 使用 TileLang FP8 GEMM，只放行 `is_cuda and (is_sm90 or is_sm100 or is_sm120)`，同时要求模型存在压缩 QSA profile；在 Ampere（A100 SM80）或 Ada（L40S/4090 SM89）上传这个参数会在启动期立即报错退出。
   - 只要 `parse_qsa_profile(hf_config)` 非空（Qwen4-35B-A3B 的 `compress_ratio = 4`），引擎无条件写入 `overrides["page_size"] = 64` 并打印日志 `Setting page size to 64 for compressed QSA (full//ratio compressed addressing).`。原因是压缩 Indexer 槽位按 `full_slot // 4` 整除寻址，任意非页对齐的逐 token 槽位都会导致块内索引错位。

## 2.2 `Qwen4ExpModel.forward`：四路 HC、异步 PLE 预取与 Breakable CUDA Graph

进入前向主循环 `Qwen4ExpModel.forward`（`models/qwen4_exp.py` L2359–2488） [[7]](https://github.com/sgl-project/sglang/blob/13e05b5/python/sglang/srt/models/qwen4_exp.py)，最值得留意的有三段设计：

1. **第 `i` 层循环里提前触发第 `i+1` 层的 PLE 异步预取（L2414–2425）**：在 Qwen4-35B-A3B 里只有第 2 层（0-indexed 层号 `layer_id = 1` 或配置指定 `ple_layer_ids`）挂着 `Qwen4ExpPLELayer`。主循环在跑它前一层（`i`）的 GDN + MoE 计算之前，就会先调用 `next_ple.start_prefetch(batch=ple_batch, forward_batch=forward_batch)`，把主机 RAM 或磁盘上的 n-gram 行通过独立 CUDA Stream（`Qwen4ExpPLELayer.__init__` L1272 创建）异步搬到 GPU 预取缓冲里；等前一层算完进到 PLE 层时，数据已经在显存里，PCIe 延迟基本被掩盖。这也是第 4 章中 PRO 6000 把 19.07 GiB PLE 搬到主机 RAM 后端到端吞吐只掉 2.2% 的源码根源。
2. **Breakable CUDA Graph 分段（L2390–2403、L2419–2420、L2127–2146）**：在 extend/prefill 阶段如果启用了可打断 CUDA Graph（`is_in_breakable_cuda_graph()`），PLE 批准备、PLE 预取、PLE 前向、PLE 状态提交以及 QSA Indexer 都会走 `_breakable_*` 包装器，在图外完成动态主机查表或稀疏索引计算，通过预先分配的 `_qsa_prefill_topk_bridges` 桥接张量把结果写回图内缓冲区，避免每次不同长度重复分配显存。
3. **四路 Hyper-Connections（HC）扩宽、层间预热归一化与尾层双返回（L2425–2487）**：
   - `configs/qwen4_exp.py` L46 强制断言 `hc_count > 1`（Qwen4-35B-A3B 为 4）；首层 `_widen_streams` 把 `[T, 2048]` 沿最后一维复制成 `[T, 8192]`，此后 40 层里所有残差流都跑在 8192 维上，进入每层注意力与 FFN 前由 `hc_norm` 和混合矩阵缩回 2048 维，算完再写回四路流。
   - 循环里还顺手把下一层的 `next_norm = next_layer.attn_hyper_connection.hc_norm` 传进当前层（仅当下一层不挂 PLE 时），把写回与下一层输入归一化融合掉，少读写一次 8192 维残差。
   - 到达最后一层后，`Qwen4ExpModel.forward` **同时返回两份隐状态**：`hidden_states`（经 `hyper_connection_mixer` 压回 `[T, 2048]`，供主模型 `lm_head` 出 logits）与 `hc_hidden_states`（保留完整 `[T, 8192]` 四路流，零拷贝直喂 MTP 草稿头）。

## 2.3 主机 PLE 表：`Qwen4ExpPinnedHostEmbedding` 的 `pinned` 与 `file` 双后端

当 `--ple-offload-embedding` 开启时，`Qwen4ExpNGramEmbedding` 会用 `Qwen4ExpPinnedHostEmbedding`（`models/qwen4_exp.py` L993–1199）替换常规的 GPU `VocabParallelEmbedding` [[7]](https://github.com/sgl-project/sglang/blob/13e05b5/python/sglang/srt/models/qwen4_exp.py)：

- **原精度驻留，gather 时现转 BF16**：`_gather_ple_embedding_from_pinned_kernel`（L960–990）是一个 30 行 Triton 内核，支持 `weight.dtype` 为 `bfloat16` 或 `float8_e4m3fn`。每行由一个 Triton program 按 `tp_vocab_start <= global_idx < tp_vocab_end` 判定归属，直接从主机 pinned 内存指针（CUDA UVA）读取 FP8 或 BF16 行并转为 BF16 写入 GPU 输出张量，外层再乘以常驻 GPU 的标量 `weight_scale`。因此 FP8/NVFP4 检查点的 PLE 表在主机里只占 **19.07 GiB**，不会膨胀成 38.15 GiB，PCIe 传输字节量也少了一半。
- **`file` 后端防统一内存爆棚（L1049–1086）**：当传入 `--ple-offload-backend file`（DGX Spark BF16 标配）时，`allocate_ple_host_table` 把 38.15 GiB PLE 表映射到本地 NVMe 文件。代码会同时挂载 `self._file_prefetcher`（通过文件描述符 `self._table_fd` 对命中的行提前做页缓存预读）以及 `self._file_rss_trimmer`（把常驻工作集 RSS 压在 **8 GiB** 上限以内），这样 128 GB 统一内存不会被 38.15 GiB 静态查表慢慢吃死。
- **PLE 扩张短卷积（`Qwen4ExpPLELayer._short_conv`，L1225–1460）**：第 2 层注入的 PLE 特征还要过一层因果深度可分离卷积，卷积核宽 `ple_conv_kernel_size = 4`、扩张率 `dilation = ngram_size = 3`，所以每条请求必须维护长度为 `(4 - 1) × 3 = 9` 步、通道数 `2048 × 4 = 8192` 的卷积历史状态，由全局 `ple_state_pool` 里的 `SHORT_CONV_PART` 统一分配，计入第 3 章的 31.55 MiB 状态单槽（占 144 KiB）。

## 2.4 QSA Indexer 并发重叠与 MTP 稀疏索引复用

看 10 层稀疏全注意力 `Qwen4ExpAttentionDecoderLayer.self_attention`（`models/qwen4_exp.py` L2153–2256） [[7]](https://github.com/sgl-project/sglang/blob/13e05b5/python/sglang/srt/models/qwen4_exp.py)，里面藏着三处省延迟的细活：

1. **小 batch 双流重叠（`_QSA_INDEXER_OVERLAP_TOKEN_THRESHOLD = 1024`，L136、L2204–2234）**：在 CUDA Graph 捕获模式下，只要当前 batch 的 token 数小于 1024（覆盖几乎全部 decode 与投机验证步），`self_attention` 会让辅助流 `self.alt_stream` 等待主流后，**在主流算 `_prepare_qkv_gate` 的同时，在 `alt_stream` 并行跑 `_compute_qsa_topk_indices`**，算完后主流等 `alt_stream` 并用 `topk_indices.record_stream(current_stream)` 通知内存池防提前回收。超过 1024 token（大 chunk prefill）时计算已打满 SM，再拆流收益低，自动退回串行。
2. **MTP decode 步跳过 Indexer（L2161–2196）**：`_compute_qsa_topk_indices_eager` 先查 `sparse_backend.should_reuse_mtp_sparse_indices(forward_batch)`；若是 MTP 草稿解码步，直接 `lookup_mtp_sparse_indices()` 复用 `draft_extend` 阶段捕获好的 top-k 块索引，整个 Indexer 甚至不进入 decode 图——这与 vLLM 的 `index_share_for_mtp_iteration` 异曲同工。
3. **3D 门控就地融合（L2247–2255）**：注意力输出之后有一道输出门控 `attn_output * sigmoid(gate)`，在 CUDA 上直接把带 stride 的 3D `gate` 视图喂给 `fused_sigmoid_mul(attn_output, gate, inplace=True)`，消掉了 `gate.reshape` 拷贝与两次独立 kernel 发射。

## 2.5 四路 HC 的 MTP 草稿头：`Qwen4ExpForCausalLMMTP`

常规模型（如 Qwen3.5 / DeepSeek）的 MTP 头是把 `[embed, hidden]` 拼成 `2H` 再过一个 `Linear(2H, H)`。但在 Qwen4 里主模型输出的是四路 HC 隐状态 `[T, 8192]`。看 `models/qwen4_exp_mtp.py`（L57–128、L166–226） [[8]](https://github.com/sgl-project/sglang/blob/13e05b5/python/sglang/srt/models/qwen4_exp_mtp.py)：

- 初始化时把 `self.config` 深拷贝，强行改写为 `num_hidden_layers = 1`、`layer_types = ["full_attention"]`、`ple_layer_ids = []`（MTP 头不挂 GDN 也不挂 PLE），并把图回放槽位宽度注册为 `self.input_embeds_hidden_size = 2048 * 4 = 8192`。
- 因为 `hc_count = 4 > 1`，它跳过 `_fuse_standard`，改走 `_fuse_residual_linear_shared`：先对 `[T, 2048]` 的 token embedding 做 `GemmaRMSNorm(2048)` + `fc_embedding(2048 → 2048)`；同时对 `[T, 8192]` 的主干四路隐状态做 `GemmaRMSNorm(8192)`，折成 `[T, 4, 2048]` 后用同一套 `fc_hidden(2048 → 2048)` 映射四条流，最后广播相加 `(input_embeds.unsqueeze(-2) + encoder_inputs).view([T, 8192])` 送入单层全注意 MTP 解码器。
- 每一步草稿解码完，`_set_hc_logits_hidden_states` 保留 `[batch, 8192]` 传给下一个草稿步（`NEXTN 3/1/4` 循环 3 步出 4 个候选 token），全程保住四路流信息而不塌陷成单流。

> **回到主线**：读通 `qwen4_exp` 四份源码后，SGLang 里的诸多“怪现象”就全有了出处——`page_size=64` 是压缩索引寻址决定的，BF16 自动卸 PLE 是钩子替你开的，主机 PLE 掉速不到 3% 是前一层 `start_prefetch` 和 Triton 原精度 gather 换来的，而 MTP 草稿省算力靠的是直接复用上一步的稀疏 top-k 索引。

---

# 第 3 章 · 双池平衡账：BF16 主 KV + FP8 Indexer 与 BF16 GDN 状态怎么分显存

拿到一张显卡，减掉 GPU 主干权重（和留 GPU 时的 PLE 表、DFlash2 草稿权重）后，剩下的静态显存要切给两个互不相通的池子：**Mamba/PLE 状态池（按并发请求数 × 槽数增长）** 和 **QSA KV 池（按所有活跃与缓存 token 总数增长）**。如果切歪了，要么 KV 池还空着一半、新请求却因为没状态槽在队列里干等，要么状态槽绰绰有余、长请求一来直接把 KV 池打爆触发重算或抢占。本章所有公式都已写进 `26-qwen4-35b-a3b-deploy/plan.py` 并有 12 个单元测试锁定，下文数字可直接复算。

## 3.1 第一本账：GDN + PLE 状态单槽（31.55 MiB vs 61.55 MiB）

一个状态槽要装下 30 层 GDN 的线性注意力循环状态、30 层 GDN 的因果卷积历史，外加第 2 层 PLE 的扩张短卷积历史：

1. **30 层 GDN SSM 状态矩阵**：每层 32 个 V 头，每头 $128 \times 128$ 矩阵。
   - 在 `--mamba-ssm-dtype bfloat16`（2 B/元素，SGLang Cookbook NVIDIA/AMD/Ascend 全线标准）下：$30 \times 32 \times 128 \times 128 \times 2 = 31,457,280\text{ B} = \mathbf{30.00\text{ MiB}}$。
   - 若切回 `float32`（4 B/元素，vLLM 默认）：$62,914,560\text{ B} = \mathbf{60.00\text{ MiB}}$。
2. **30 层 GDN 因果卷积状态**：每层卷积通道 `conv_dim = 2 × 16 × 128 + 32 × 128 = 8,192`，状态长度 `conv_k - 1 = 3`，BF16 存储：$30 \times 3 \times 8,192 \times 2 = 1,474,560\text{ B} = \mathbf{1.40625\text{ MiB}}$。
3. **1 层 PLE 扩张短卷积状态**：通道 `hidden_size × hc_count = 2,048 × 4 = 8,192`，状态长度 `(4 - 1) × 3 = 9`，BF16 存储：$8,192 \times 9 \times 2 = 147,456\text{ B} = \mathbf{0.140625\text{ MiB}}$（144 KiB）。

三项相加，得到 Qwen4-35B-A3B 在 SGLang 下的精确单槽账单：

- **BF16 SSM 单槽**：$31,457,280 + 1,474,560 + 147,456 = 33,079,296\text{ B} = \mathbf{31.546875\text{ MiB}}$（正文写作 **31.55 MiB**）。
- **FP32 SSM 单槽**：$62,914,560 + 1,474,560 + 147,456 = 64,536,576\text{ B} = \mathbf{61.546875\text{ MiB}}$（正文写作 **61.55 MiB**）。

SGLang Cookbook 在全部 NVIDIA、AMD 与昇腾配方里把 `--mamba-ssm-dtype bfloat16` 写死，原因很实在：在 `extra_buffer`（每请求 5 槽）叠加 MTP（+4 槽）或 DFlash2（+8 槽）后，单条并发请求要占 **9 槽（MTP）到 13 槽（DFlash2）**。用 BF16 时单请求状态池是 **283.9 MiB（MTP） / 410.1 MiB（DFlash2）**；若用 FP32，单请求立刻飙到 **553.9 MiB / 800.1 MiB**，在 32 GB RTX 5090 或高并发 96 GB PRO 6000 上直接腰斩最大并发数。只有当你在超长 256K+ 多轮摘要里观测到数值漂移时，才需要回退 `float32`。

## 3.2 第二本账：BF16 主 KV + FP8 Indexer（20.3125 KiB/tok）与 64-token 页粒度

10 层 QSA 的每 token KV 缓存由主 KV 和压缩 Indexer 两部分组成：

1. **BF16 主 KV**：10 层 × K/V 两份 × 2 个 KV 头 × 头维 256 × 2 字节 = **$20,480\text{ B/tok} = \mathbf{20.00\text{ KiB/tok}}$**。
2. **QSA 压缩 Indexer 缓存**：10 层 × 1 个索引头 × 头维 128 ÷ 压缩比 4：
   - 开启 `--qsa-indexer-dtype fp8_e4m3`（1 字节，SM90/100/120）：$10 \times 128 / 4 \times 1 = \mathbf{320\text{ B/tok}}$（0.3125 KiB/tok）。
   - 未开 FP8（BF16 索引，2 字节，SM80/89 或默认回退）：$\mathbf{640\text{ B/tok}}$（0.625 KiB/tok）。

合并单价：

| 并行与 Indexer 精度 | 主 KV / tok | Indexer / tok | 每卡合计 / tok | 单页（`page_size=64`）大小 | 100K token 占显存 | 1M（1,048,576）占显存 |
|---|---|---|---|---|---|---|
| TP1 + FP8 Indexer（主推） | 20.00 KiB | 0.3125 KiB | **20.3125 KiB（20,800 B）** | 1.27 MiB | 1.98 GiB | **20.31 GiB** |
| TP1 + BF16 Indexer | 20.00 KiB | 0.625 KiB | 20.625 KiB（21,120 B） | 1.29 MiB | 2.01 GiB | 20.63 GiB |
| TP2 + FP8 Indexer（2 KV 头切分） | 10.00 KiB | 0.3125 KiB | **10.3125 KiB（10,560 B）** | 0.64 MiB | 1.01 GiB | **10.31 GiB** |

注意 TP2 的一个小细节：主 KV 只有 2 个头，TP2 每卡恰好切走 1 个头，主 KV 减半到 10 KiB/tok；但 Indexer 只有 1 个头（`indexer_kv_heads = 1`），TP2 无法再切分，因此每卡保留 320 B/tok，合计 10,560 B/tok（不是严格折半的 10,400 B）。另外，强制 `page_size = 64` 意味着 RadixCache 前缀复用的最小对齐单位是 64 token——系统提示词尾部的零头（不足 64 token）不会被命中，每条活跃序列末尾平均也会浪费 32 token（约 0.64 MiB）页内碎片，对 8K 以上请求影响不足 0.4%，对几百 token 的短请求在规划并发时要多留 5% 冗余。

## 3.3 一个槽值多少 token？以及 2K 到 1M 的双池平衡配比

把状态单槽除以单 token KV，立得兑换率：

- **BF16 状态 + FP8 Indexer**：$33,079,296 / 20,800 \approx \mathbf{1,590.35\text{ token/槽}}$。
- **FP32 状态 + FP8 Indexer**：$64,536,576 / 20,800 = \mathbf{3,102.72\text{ token/槽}}$。

沿用 SGL-24 推导的双池平衡公式：若工作负载平均活跃序列长度为 $L$，RadixCache 状态保留策略每条请求占 $S$ 槽（`extra_buffer` 为 5，`extra_buffer_lazy` 为 4，`no_buffer` 为 3，`radix_off` 为 1），投机解码额外占 $D$ 槽（`none` 为 0，`mtp` NEXTN 3/1/4 为 4，`dflash2` block 8 为 8），则让两池同时打满的平衡配比（状态池容量 ÷ KV 池容量）为：

$$r = \frac{(S + D) \cdot \text{slot\_bytes}}{L \cdot \text{kv\_bytes}}$$

下表是 `plan.py` 算出的 7 个典型上下文长度 × 4 种配置组合的精确平衡比（BF16 GDN + FP8 Indexer）：

| 平均长度 $L$（token） | 无投机 `extra_buffer` ($S+D=5$) | MTP NEXTN `extra_buffer` ($S+D=9$) | DFlash2 `extra_buffer` ($S+D=13$) | MTP + 关 Radix (`radix_off`, $S+D=5$) | 主导瓶颈池 |
|---|---|---|---|---|---|
| 2,048（短问答/代码补全） | 3.88 | **6.99** | **10.10** | 3.88 | 极度偏向状态池 |
| 4,096（常规对话） | 1.94 | 3.49 | **5.05** | 1.94 | 明显偏向状态池 |
| 9,216（8K 进 1K 出基准） | 0.86 | **1.55** | **2.24** | **0.86** | 状态池略大于 KV 池 |
| 32,768（32K 多轮 Agent） | 0.24 | **0.44** | 0.63 | 0.24 | 转向 KV 池主导 |
| 131,072（128K 文档阅读） | 0.06 | 0.11 | **0.16** | 0.06 | 绝大部分显存归 KV 池 |
| 262,144（256K 仓库分析） | 0.03 | 0.05 | 0.08 | 0.03 | 几乎全归 KV 池 |
| 1,048,576（1M 极限窗口） | 0.01 | 0.01 | 0.02 | 0.01 | 100% 拼 KV 池大小 |

![序列从 2K 拉到 128K，DFlash2 双池平衡配比从 10.10 骤降到 0.16](assets/26-qwen4-35b-a3b-deploy/fig-06.svg)

这张图最直观的教训是：**在混合注意力模型上，根本不存在一个放之四海而皆准的静态切池比例。** 同样跑 DFlash2，做 2K 短代码补全时状态池应该是 KV 池的 **10.10 倍**（91% 剩余显存给状态槽），而做 128K 长文档问答时状态池只需要 KV 池的 **0.16 倍**（仅 14% 给状态槽，86% 留给 KV）。

## 3.4 什么时候显式钉死并发，以及何时该分流给 vLLM

在 SGLang 里控制两池有两个直接抓手：

1. **显存宽裕的数据中心卡（H200 / B200 / B300）**：如果线上就是明确的短对话或高并发 Agent（如 $L \le 8\text{K}$），且发现启动日志里状态池槽位远少于预期并发数，用 `--max-mamba-cache-size` 或调整 `--mamba-full-memory-ratio` 把状态池配额拉齐到目标并发 × $(S+D)$，不要让 KV 池空置着却把请求卡在 Mamba 槽分配上。
2. **显存紧张的 32 GB 消费卡（RTX 5090）**：剩余显存只有 2.18–4.23 GiB，此时绝不能把状态槽挥霍在 `extra_buffer`（5 槽）上。开启 `--disable-radix-cache` 把 $S$ 从 5 压到 1，单条 MTP 请求的状态开销瞬间从 9 槽（283.9 MiB）降到 5 槽（157.7 MiB），再叠加 `--max-running-requests 4 --max-total-tokens 16384`，就可以把状态池锁定在约 0.62 GiB、KV 池锁定在约 0.32 GiB，把剩下来的每一百 MiB 留给 CUDA Graph 和激活工作区。
3. **反例与失效边界**：因为 SGLang 的主 KV 维持在 20.3125 KiB/tok，单条 1,048,576 token 序列光主 KV 就要 **20.31 GiB**（还不算状态槽与激活）。在一张 96 GB RTX PRO 6000（NVFP4 留 PLE 在 GPU 后剩余 35.75–36.86 GiB）上，跑满 1M 上下文并发上限不过 1 条多；而在 32 GB RTX 5090 上连一条 256K 序列（5.08 GiB 主 KV）都装不进剩下的 4.23 GiB。**遇到 256K–1M 多并发业务，正确做法是把该租户路由到启用原生 NVFP4 主 KV（5.938 GiB / 1M）的 vLLM，而不是在 SGLang 上把 `--mem-fraction-static` 硬推到 0.98 赌 OOM。**

> **回到主线**：BF16 GDN 把状态单槽压到 31.55 MiB、让 1 槽等价于 1,590 个 KV token，使 SGLang 在 2K–32K 高并发场景里游刃有余；但 20.3125 KiB/tok 的 BF16 主 KV 给单卡超长上下文划下了清晰上限，超过 128K 多并发就该把流量交回 vLLM。

---

# 第 4 章 · 按卡型三级外移：数据中心、工作站、32 GB 消费卡与 16 GB 实验性分页

硬件显存从 288 GB（B300）到 16 GB 跨度整整 18 倍。SGLang 没有试图用一套通用参数强行兼容所有显卡，而是围绕 NVFP4 / FP8 / BF16 三套权重，设计了清晰的三级外移阶梯：**96 GB 以上卡全留 GPU（或仅 BF16 自动卸 PLE）→ 32 GB 消费卡全专家留 GPU、仅卸 19.07 GiB PLE 到主机 RAM → 16 GB 显卡把 256 个路由专家也按层分页到 24 GiB 主机内存，每层只留 32 个热专家在 GPU** [[5]](https://github.com/sgl-project/sglang/blob/13e05b5/docs/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.mdx)。

![从 96 GB 到 16 GB 显存，SGLang 分三级把权重往主机与磁盘外移](assets/26-qwen4-35b-a3b-deploy/fig-04.svg)

## 4.1 全卡型 16 组离线显存账总表（`plan.py` 估算）

下表全部由 `26-qwen4-35b-a3b-deploy/plan.py` 按统一口径（`L = 9,216` 即 8K 进 1K 出、`--mamba-ssm-dtype bfloat16`、`--qsa-indexer-dtype fp8_e4m3`、扣除 900 MiB CUDA 上下文开销、DFlash2 草稿额外计入 1.12 GiB 估算）产出，属于**上线前的离线规划估算**，不替代真机实测：

| 卡型（显存 / 带宽） | 精度 | 投机 | PLE 放置 | `mem_frac` | 每卡权重 (GiB) | 主机 PLE (GiB) | 剩余两池 (GiB) | 平衡比 $r$ | 估算并发 | 估算 KV 容量 (tok) |
|---|---|---|---|---|---|---|---|---|---|---|
| B300 288G (8.0 TB/s) | BF16 | MTP | 主机 RAM | 0.85 | 67.69 | 38.15 | 159.36 | 1.55 | 349 | 3,222,179 |
| B300 288G (8.0 TB/s) | FP8 | DFlash2 | 留 GPU | 0.85 | 57.14 | 0.00 | 169.91 | 2.24 | 293 | 2,704,358 |
| B200 180G (8.0 TB/s) | BF16 | MTP | 主机 RAM | 0.85 | 67.69 | 38.15 | 83.76 | 1.55 | 183 | 1,693,623 |
| B200 180G (8.0 TB/s) | FP8 | DFlash2 | 留 GPU | 0.85 | 57.14 | 0.00 | 94.31 | 2.24 | 162 | 1,501,115 |
| H200 141G (4.8 TB/s) | BF16 | MTP | 主机 RAM | 0.85 | 67.69 | 38.15 | 50.90 | 1.55 | 111 | 1,029,184 |
| H200 141G (4.8 TB/s) | FP8 | MTP | 留 GPU | 0.85 | 56.03 | 0.00 | 62.57 | 1.55 | 137 | 1,265,118 |
| H200 141G (4.8 TB/s) | FP8 | DFlash2 | 留 GPU | 0.85 | 57.14 | 0.00 | 61.45 | 2.24 | 106 | 978,084 |
| PRO 6000 96G (1.79 TB/s) | FP8 | DFlash2 | 主机 RAM | 0.85 | 38.07 | 19.07 | 42.44 | 2.24 | 73 | 675,459 |
| PRO 6000 96G (1.79 TB/s) | NVFP4 | MTP | 留 GPU | 0.85 | 43.64 | 0.00 | 36.86 | 1.55 | 80 | 745,373 |
| PRO 6000 96G (1.79 TB/s) | NVFP4 | DFlash2 | 留 GPU | 0.85 | 44.76 | 0.00 | 35.75 | 2.24 | 61 | 568,952 |
| DGX Spark 128G (0.27 TB/s) | BF16 | MTP | `file` mmap | 0.70 | 67.69 | 38.15 (磁盘) | 21.29 | 1.55 | 46 | 430,495 |
| DGX Spark 128G (0.27 TB/s) | FP8 | MTP | 统一内存 | 0.60 | 36.95 | 19.07 | 39.32 | 1.55 | 86 | 795,063 |
| DGX Spark 128G (0.27 TB/s) | NVFP4 | DFlash2 | 留 GPU 分配 | 0.65 | 44.76 | 0.00 | 37.87 | 2.24 | 65 | 602,726 |
| RTX 5090 32G (1.79 TB/s) | NVFP4 | None | 主机 RAM | 0.90 | 24.57 | 19.07 | 3.30 | 0.86 | 9 | 91,407 |
| RTX 5090 32G (1.79 TB/s) | NVFP4 | DFlash2 | 主机 RAM | 0.90 | 25.69 | 19.07 | 2.18 | 2.24 | 3 | 34,712 |
| RTX 5090 32G (1.79 TB/s) | NVFP4 | MTP (`radix_off`) | 主机 RAM | 0.93 | 24.57 | 19.07 | 4.23 | 0.86 | 12 | 117,149 |

从表里一眼能看出两个直觉之外的结论：第一，在 H200 141G 上，**FP8 留 PLE 在 GPU（56.03 GiB）反而比 BF16 卸 PLE 到主机（67.69 GiB）多出 11.67 GiB 的可用两池显存**，还省掉 38.15 GiB 主机内存与 PCIe 查表；第二，在 32 GB RTX 5090 上，NVFP4 + DFlash2 扣完权重和草稿只剩 2.18 GiB 两池空间，所以 Cookbook 里 5090 的 DFlash2 配方靠开启 RadixCache + `--max-total-tokens 32768` 控制在约 **29.6 GiB** 峰值显存，而 5090 的 MTP 配方为了给 FlashInfer GDN + NEXTN 4 槽留缓冲，反而必须关闭 RadixCache 并把 `--max-total-tokens` 压到 16,384。

## 4.2 数据中心单卡（B300 / B200 / H200）：BF16 与 FP8 生产命令

在单卡 H200（141 GB）、B200（180 GB）或 B300/GB300（288 GB）上，Qwen4-35B-A3B 均无需切多卡 TP（TP1 零通信开销，多卡优先走数据并行 DP 扩吞吐）。FP8 留 GPU + NEXTN 3/1/4 是综合吞吐与显存最省心的起步配置；若评测或业务要求原始 BF16 权重，只换 `--model-path Qwen/Qwen4-35B-A3B`，引擎会自动把 38.15 GiB PLE 卸进主机 RAM（确保宿主机可用 RAM ≥ 64 GiB）。

H200 / B200 / B300 单卡 FP8 + 内置 MTP（NEXTN 3/1/4）启动命令：

```bash
sglang serve \
  --model-path Qwen/Qwen4-35B-A3B-FP8 \
  --trust-remote-code \
  --tp 1 \
  --qsa-indexer-dtype fp8_e4m3 \
  --linear-attn-prefill-backend flashinfer \
  --linear-attn-decode-backend flashinfer \
  --mamba-ssm-dtype bfloat16 \
  --speculative-algorithm NEXTN \
  --speculative-num-steps 3 \
  --speculative-eagle-topk 1 \
  --speculative-num-draft-tokens 4 \
  --reasoning-parser auto \
  --tool-call-parser auto \
  --host 0.0.0.0 \
  --port 30000
```

若需要把单机 8 张 H200 / B200 跑满吞吐，不建议把 35B-A3B 切成 TP8（主 KV 只有 2 个头，TP 超过 2 后 KV 会被多卡复制，且每步 40 层 AllReduce 拖慢单流解码），而应起 8 个 TP1 实例前挂 SGLang Router 做前缀感知负载均衡。

## 4.3 RTX PRO 6000（96 GB）与 RTX 5090（32 GB）：PLE 卸载代价实测拆解

把 19.07 GiB 的 FP8 PLE 表从显存挪到主机 RAM，到底会损失多少速度？SGLang Cookbook §2.7 给出了同模型（`RadixArk/Qwen4-35B-A3B-NVFP4`）、同协议（10 条合成提示，固定 8,192 输入 + 1,024 输出，`c = 1`，NEXTN 3/1/4，Triton 注意力/GDN 后端，1 次全长 warmup，seed 42）的三档硬对比 [[5]](https://github.com/sgl-project/sglang/blob/13e05b5/docs/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.mdx)：

| 硬件 | PLE 放置位置 | 端到端输出吞吐 (tok/s) | 平均接受长度 (tok/step) | 中位 decode (tok/s) | 中位 TTFT (s) | 峰值显存 (GiB) |
|---|---|---|---|---|---|---|
| RTX PRO 6000 (96 GB) | 留在 GPU | **204.17** | **3.49** | **400.91** | 2.096 | **46.89** |
| RTX PRO 6000 (96 GB) | 卸到主机 RAM | **199.75** (-2.2%) | **3.37** | **381.53** (-4.8%) | 2.094 | **27.86** (-19.03 GiB) |
| Desktop RTX 5090 (32 GB) | 卸到主机 RAM | **248.74** | **3.30** | 中位 TPOT **2.25 ms** | **1.381** | **27.72** |

![NVFP4 把 PLE 卸到主机后，RTX 5090 峰值显存 27.72 GiB 跑出 248.74 tok/s](assets/26-qwen4-35b-a3b-deploy/fig-02.svg)

这三行实测数据里藏着三个直接影响上线配置的工程判断：

1. **PLE 卸到主机 RAM 是极划算的显存交易**：在同一张 PRO 6000 上，把 19.07 GiB PLE 搬到主机 RAM，峰值显存直降 **19.03 GiB**（46.89 → 27.86 GiB），TTFT 几乎纹丝不动（2.096 s vs 2.094 s），端到端吞吐只掉了 **2.2%**（204.17 → 199.75 tok/s），中位 decode 仅降 4.8%（400.91 → 381.53 tok/s）。原因是第 2 章源码走读里看到的 Layer 1 异步 `start_prefetch` + FP8 原精度 Triton UVA gather，把单步查表字节压到极小（4 个验证 token × 2048 B = 8 KiB/步），完全隐藏在上一层 GDN+MoE 计算后面。
2. **为什么 32 GB RTX 5090 端到端比 96 GB PRO 6000 还快（248.74 vs 199.75 tok/s）**：两张卡都是 SM120 Blackwell、同为 1,792 GB/s GDDR7 带宽，但桌面 RTX 5090 的 boost 核心频率与热功耗墙高于工作站卡 PRO 6000，体现在 8K prefill 的 TTFT 上就是 **1.381 s vs 2.094 s**，光首 token 延迟就快出 0.71 秒，拉高了整段 8K/1K 的端到端吞吐（中位 TPOT 2.25 ms，约合 444 tok/s 峰值解码节奏）。需要注意 Cookbook 也诚实标注：合成 `random-ids` 提示常产生重复输出，容易把投机平均接受长度推高到 3.30–3.49，真实线上业务的平均接受长度通常会更低。
3. **RTX 5090 上 MTP 与 DFlash2 两套配方的显存差异**：Cookbook §2.6 与 `qwen4.jsx` 为 5090 明确拆了两套参数 [[10]](https://github.com/sgl-project/sglang/blob/13e05b5/docs/src/snippets/configs/Qwen/qwen4.jsx)——`None` 与 `DFlash2` 允许开 RadixCache（`--mem-fraction-static 0.90 --max-total-tokens 32768 --max-running-requests 16 --chunked-prefill-size 2048 --cuda-graph-backend-prefill disabled`，峰值约 27.9–29.6 GiB），而 `MTP`（FlashInfer GDN + NEXTN 3/1/4，峰值约 28.8 GiB）必须关掉 RadixCache 并压紧预填充块与并发上限（`--mem-fraction-static 0.93 --disable-radix-cache --max-total-tokens 16384 --max-running-requests 4 --chunked-prefill-size 512 --cuda-graph-max-bs-decode 4 --cuda-graph-backend-prefill disabled`）。宿主机均需预留至少 **25 GiB** 空闲 RAM 给 PLE 表，另加启动与操作系统余量。

RTX 5090 32 GB（NVFP4 + 主机 PLE + NEXTN 3/1/4）完整启动命令：

```bash
sglang serve \
  --model-path RadixArk/Qwen4-35B-A3B-NVFP4 \
  --trust-remote-code \
  --tp 1 \
  --qsa-indexer-dtype fp8_e4m3 \
  --linear-attn-prefill-backend flashinfer \
  --linear-attn-decode-backend flashinfer \
  --mamba-ssm-dtype bfloat16 \
  --ple-offload-embedding \
  --disable-radix-cache \
  --mem-fraction-static 0.93 \
  --max-total-tokens 16384 \
  --max-running-requests 4 \
  --chunked-prefill-size 512 \
  --cuda-graph-max-bs-decode 4 \
  --cuda-graph-backend-prefill disabled \
  --speculative-algorithm NEXTN \
  --speculative-num-steps 3 \
  --speculative-eagle-topk 1 \
  --speculative-num-draft-tokens 4 \
  --reasoning-parser auto \
  --tool-call-parser auto \
  --host 0.0.0.0 \
  --port 30000
```

RTX PRO 6000 96 GB（NVFP4 + PLE 留 GPU + DFlash2 块校验）完整启动命令：

```bash
sglang serve \
  --model-path RadixArk/Qwen4-35B-A3B-NVFP4 \
  --trust-remote-code \
  --tp 1 \
  --qsa-indexer-dtype fp8_e4m3 \
  --linear-attn-prefill-backend flashinfer \
  --linear-attn-decode-backend flashinfer \
  --mamba-ssm-dtype bfloat16 \
  --no-ple-offload-embedding \
  --mem-fraction-static 0.85 \
  --chunked-prefill-size 8192 \
  --speculative-algorithm DFLASH \
  --speculative-draft-model-path RadixArk/Qwen4-35B-A3B-Dflash2 \
  --speculative-dflash-block-size 8 \
  --speculative-draft-kv-cache-dtype bf16 \
  --speculative-use-block-verification \
  --reasoning-parser auto \
  --tool-call-parser auto \
  --host 0.0.0.0 \
  --port 30000
```

## 4.4 DGX Spark（GB10，128 GB 统一内存）的三档内存守则

DGX Spark 只有一个共享的 128 GB LPDDR5X 统一内存池（带宽约 273 GB/s），GPU 显存分配和主机 RAM 里的 PLE 表吃的是同一块池子，因此把普通显卡那套 `--mem-fraction-static 0.85` 照搬过去，加载完权重和 PLE 后会直接触发系统 OOM Killer。Cookbook §2.2 按三种精度分别定出了安全水位 [[5]](https://github.com/sgl-project/sglang/blob/13e05b5/docs/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.mdx)：

- **BF16（总权重 105.84 GiB，含 38.15 GiB PLE）**：必须加 `--ple-offload-embedding --ple-offload-backend file` 与 `--mem-fraction-static 0.70`。通过 `file` 后端把 38.15 GiB PLE 映射到 NVMe，并由第 2 章提到的 `_file_rss_trimmer` 将常驻内存压在 **8 GiB** 上限内，才能把 67.69 GiB 主干、KV/GDN 池和操作系统一起塞进 128 GB。
- **FP8（总权重 56.03 GiB，含 19.07 GiB PLE）**：保持 PLE 在统一内存，**None / MTP 用 `--mem-fraction-static 0.60`**，**DFlash2 用 `--mem-fraction-static 0.65`**，整机留出约 **29 GiB** 空闲 RAM 余量。
- **NVFP4（总权重 43.64 GiB，含 19.07 GiB PLE）**：显式传 `--no-ple-offload-embedding` 让 PLE 走 GPU 分配器，三档投机统一用 `--mem-fraction-static 0.65`，整机留出约 **27–31 GiB** 空闲 RAM 余量。

DGX Spark 跑 BF16 + `file` 后端 mmap + NEXTN 3/1/4 的启动命令：

```bash
sglang serve \
  --model-path Qwen/Qwen4-35B-A3B \
  --trust-remote-code \
  --tp 1 \
  --qsa-indexer-dtype fp8_e4m3 \
  --linear-attn-prefill-backend flashinfer \
  --linear-attn-decode-backend flashinfer \
  --mamba-ssm-dtype bfloat16 \
  --ple-offload-embedding \
  --ple-offload-backend file \
  --mem-fraction-static 0.70 \
  --speculative-algorithm NEXTN \
  --speculative-num-steps 3 \
  --speculative-eagle-topk 1 \
  --speculative-num-draft-tokens 4 \
  --reasoning-parser auto \
  --tool-call-parser auto \
  --host 0.0.0.0 \
  --port 30000
```

## 4.5 16 GB 显存实验性分页专家：为什么 32 常驻比 30 常驻快 5 倍

如果你的显卡只有 **16 GB VRAM**（且主机有 64 GB 以上 RAM，显卡为 SM90/SM100/SM120 以支持 FP8 QSA Indexer），连 NVFP4 的 24.57 GiB 主干都放不下，这时候就需要第三级外移——**分页专家（`--enable-paged-experts`）** [[5]](https://github.com/sgl-project/sglang/blob/13e05b5/docs/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.mdx) [[10]](https://github.com/sgl-project/sglang/blob/13e05b5/docs/src/snippets/configs/Qwen/qwen4.jsx)。

它的设计很精巧：把每层 256 个路由专家的后备存储放在 **24 GiB 主机内存**（`--paged-experts-host-memory-gb 24`）里，GPU 显存里每层只开 **32 个常驻槽位**（`--paged-experts-num-resident 32`），按需换入换出。**为什么偏偏是 32 个槽位，而不是 30 个？**

算一笔乘法就懂了：NEXTN `3/1/4` 在每一次目标模型验证步里同时处理 **4 个 token 位置**，每个 token 路由到 **top-8** 个专家，最坏情况下这 4 个位置互不重叠，单层一次前向最多命中 **$4 \times 8 = 32$ 个不同专家**。

- 当 GPU 每层只有 **30 个**常驻槽时，一次 NEXTN 验证就可能触发槽位不够、被迫拆成多次同步换页，**decode CUDA Graph 无法捕获只能关闭**（`--cuda-graph-backend-decode disabled`），结果 19 条测试请求的解码速度跌到 **12.9–20.4 tok/s**（峰值显存 12.07 GiB / 12,363 MiB）。
- 当 GPU 每层多给 2 个槽提到 **32 个**常驻槽后，单次验证最坏 32 个专家刚好能在一趟内全部装进槽位，**decode CUDA Graph 得以保持开启**，速度直接跃升到 **98–99 tok/s 中位解码**（两轮 12 条 prompt 实测分别为 **99.5 tok/s** 与 **98.2 tok/s**，24 条里 23 条落在 85–107 tok/s、最高 121 tok/s），而峰值显存只多了 0.18 GiB（**12.25 GiB** / 12,549 MiB）！

![16 GB 分页常驻从 30 提到 32，保住 CUDA Graph 后解码涨 5 倍](assets/26-qwen4-35b-a3b-deploy/fig-07.svg)

顺带解释图里最后一条“早期 30 常驻 NEXTN `1/1/2` 达到 101.62 tok/s（VRAM 11.86 GiB，进程树 PSS 43.53 GiB）”：因为 `1/1/2` 一次只验证 2 个位置，最坏 $2 \times 8 = 16 \le 30$ 个专家，同样能一趟装完并保住 CUDA Graph，验证了上述乘法公式的普适性。

16 GB GPU（实验性分页专家 + 主机 PLE + NEXTN 3/1/4）完整命令如下（注意 `--disable-shared-experts-fusion`、`--moe-runner-backend marlin` 与 `--speculative-moe-runner-backend triton` 不可漏）：

```bash
sglang serve \
  --model-path RadixArk/Qwen4-35B-A3B-NVFP4 \
  --trust-remote-code \
  --tp 1 \
  --qsa-indexer-dtype fp8_e4m3 \
  --mamba-ssm-dtype bfloat16 \
  --linear-attn-prefill-backend flashinfer \
  --linear-attn-decode-backend flashinfer \
  --enable-paged-experts \
  --paged-experts-num-resident 32 \
  --paged-experts-host-memory-gb 24 \
  --ple-offload-embedding \
  --disable-shared-experts-fusion \
  --disable-radix-cache \
  --moe-runner-backend marlin \
  --speculative-moe-runner-backend triton \
  --speculative-algorithm NEXTN \
  --speculative-num-steps 3 \
  --speculative-eagle-topk 1 \
  --speculative-num-draft-tokens 4 \
  --context-length 16384 \
  --max-total-tokens 16384 \
  --max-running-requests 1 \
  --chunked-prefill-size 512 \
  --mem-fraction-static 0.85 \
  --cuda-graph-backend-prefill disabled \
  --reasoning-parser auto \
  --tool-call-parser auto \
  --host 0.0.0.0 \
  --port 30000
```

这里必须附两条诚实边界：Cookbook §2.8 明确说明，2026-12-08 的这组 98–99 tok/s 数据是**把 16 GB 命令跑在一张 96 GB RTX PRO 6000（宿主机 499 GB RAM、容器未设内存硬限）上测得的**，尚未在物理 16 GB 显卡和严格 64 GB 内存宿主上完成实机验收；同时首轮运行后 `docker stats` 测得容器内存达 **60.87 GiB**（24 GiB 专家后端 + 19.07 GiB PLE + 服务端运行内存），如果宿主机只有 64 GB RAM 且还要跑桌面或容器编排，极易触碰主机内存红线，实测前务必准备好 swap 或 96 GB 以上主机内存。

> **回到主线**：把权重拆成“GPU 主干 + PLE + 分页专家”三级外移后，SGLang 让 Qwen4-35B-A3B 从 288 GB B300 一路铺到了 32 GB RTX 5090（248.74 tok/s 实测）乃至实验性 16 GB 显存（12.25 GiB 显存、98–99 tok/s），而每降一档显存的关键都是先保住 decode CUDA Graph 与足够的主机内存。

---

# 第 5 章 · 投机解码与 MoE 后端：内置 MTP（NEXTN）还是外挂 DFlash2

Qwen4-35B-A3B 单步只激活约 3B 参数（FP8 权重读取约 4.5 GB，NVFP4 更低），在 H200 / B200 / PRO 6000 / 5090 上小 batch 解码全卡在显存带宽墙上，算力单元大部分时间空转。想把单流解码拉过 300 tok/s，或者把中等并发拉过 1,700 tok/s，投机解码不是可选项而是主杠杆。在 SGLang 里有两条互斥路线，且与 SM12x 上的 MoE 后端选择紧密耦合。

## 5.1 内置 MTP（NEXTN）与外挂 DFlash2 逐项对比

| 比较项 | 内置 MTP（`--speculative-algorithm NEXTN`） | 外挂 DFlash2（`--speculative-algorithm DFLASH`） |
|---|---|---|
| 权重来源 | 复用主模型自带的 1 层全注意 MTP 头（0 额外下载） | 额外拉取 `RadixArk/Qwen4-35B-A3B-Dflash2` [[11]](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) |
| 生成机制 | 自回归跑 3 步草稿（`3/1/4`），每次验证 4 个位置 | 块扩散一次并行吐出 `block_size=8` 整块草稿 + `--speculative-use-block-verification` |
| 状态池额外槽 $D$ | **4 槽**（BF16 下 +126.2 MiB/请求） | **8 槽**（BF16 下 +252.4 MiB/请求） |
| 显存额外占位 | 0（已在主干权重内） | 额外约 1.1–1.2 GiB 草稿权重 + BF16 草稿 KV 缓存 |
| 硬件与精度覆盖 | NVIDIA / AMD（写作 `EAGLE`）/ 真武 PPU / 昇腾 A5 / 16 GB 分页 | **仅 NVIDIA**；PRO 6000 与 DGX Spark 仅支持 FP8/NVFP4；禁 16 GB 分页 |
| 镜像前置要求 | 官方 `lmsysorg/sglang:qwen4` 直接可用 | 需要包含 Qwen4 DFlash 隐状态捕获改动的源码构建（`qwen4.jsx` 注明尚未进早期 `qwen4` 镜像） |
| 实测表现 | 8K/1K `c=1`：PRO 6000 400.91 tok/s decode（204.17 e2e）；5090 248.74 e2e | ShareGPT `temp=0.6` PRO 6000 NVFP4：c=1 **320.3** / c=8 **1,167.8** / c=32 **1,757.2 tok/s** |

## 5.2 DFlash2 块校验在 PRO 6000 上的吞吐阶梯

Cookbook §2.5 在一张 96 GB RTX PRO 6000（NVFP4、PLE 留 GPU、Marlin 路由专家、ShareGPT 真实对话、`temp = 0.6`、开启 `--speculative-use-block-verification` 与 `--speculative-dflash-block-size 8`）上测出了三档并发吞吐 [[5]](https://github.com/sgl-project/sglang/blob/13e05b5/docs/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.mdx)：

![PRO 6000 上 NVFP4 加 DFlash2（Marlin）在 c=32 跑到 1,757.2 tok/s](assets/26-qwen4-35b-a3b-deploy/fig-03.svg)

看三组数字的扩展斜率很有意思：

- **单流 `c = 1` 达到 320.3 tok/s**：这是真实 ShareGPT 对话、`temp = 0.6` 采样下的数字（不像 §2.7 的合成 `random-ids` 会偏高），块扩散一次出 8 token 的并行草稿把单次显存读权重的产出放大到近 3 倍。
- **并发 `c = 8` 达到 1,167.8 tok/s（相对 `c = 1` 扩展 3.65 倍）**：单用户均值仍维持在 **146.0 tok/s**，8 路并发几乎没有明显排队感。
- **并发 `c = 32` 达到 1,757.2 tok/s（相对 `c = 1` 扩展 5.49 倍）**：虽然从 `c=8` 到 `c=32` 并发翻了 4 倍，总吞吐仍继续上涨 50.5%（单用户均值 54.9 tok/s），说明 `--speculative-use-block-verification` 在中并发下仍维持了正收益，没有像传统多步自回归草稿那样在中并发时被草稿步本身拖慢。

## 5.3 SM12x 上的 MoE 后端分叉：Marlin（W4A16）vs `flashinfer_cutlass`（W4A4）

在 Blackwell 消费/工作站卡（SM120：RTX PRO 6000、RTX 5090）上跑 `RadixArk/Qwen4-35B-A3B-NVFP4` 时，SGLang 默认自动选用 **Marlin** 后端运行 ModelOpt NVFP4 路由专家（W4A16：权重量化为 NVFP4，激活保持 BF16 反量化计算）。它和 `--moe-runner-backend flashinfer_cutlass`（W4A4：权重和激活全走 NVFP4 Tensor Core）的取舍被 Cookbook §2.5 说得很透 [[5]](https://github.com/sgl-project/sglang/blob/13e05b5/docs/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.mdx)：

- **选默认 Marlin（W4A16）的场景**：单流低延迟、中等并发（`c = 1` 到 `c = 32`）以及所有 **DFlash2** 负载。在 decode 小 batch 矩阵乘里，反量化开销完全被显存带宽盖住，而 Marlin 免去了动态激活量化内核的启动延迟与额外精度损失，跑出上述 320.3 / 1,167.8 / 1,757.2 tok/s 的最高 DFlash2 吞吐。
- **切 `--moe-runner-backend flashinfer_cutlass`（W4A4）的场景**：两类计算密集负载——一是 **8K 以上长 prompt 的首 token 延迟（TTFT）**，Cookbook 实测在 8K 输入下切 `flashinfer_cutlass` 可把 TTFT 再压低 **9%–10%**；二是 **`c = 32` 高并发叠加 NEXTN 投机验证**（一次验证 $32 \times 4 = 128$ 个 token），此时 MoE 已从带宽瓶颈跨入算力瓶颈，W4A4 的 FP4 Tensor Core 吞吐优势才体现出来。

## 5.4 开启 DFlash2 之前必须核对的 4 条红线

1. **检查构建版本**：`qwen4.jsx` L182 明确提示，DFlash2 依赖“Qwen4 DFlash hidden-state capture”改动，早期打标的 `lmsysorg/sglang:qwen4` 镜像未必包含它；若启动后报 DFlash 捕获隐状态失败或缺失辅助层输出，需要按第 1 节安装流从 PR `#55182` / 最新 `main` 源码重装 `pip install -e "python"`。
2. **参数名用 `--speculative-dflash-block-size 8`**：不要与 NEXTN 的 `--speculative-num-draft-tokens` 混用，同时必须成套带上 `--speculative-draft-kv-cache-dtype bf16` 与 `--speculative-use-block-verification`。
3. **不要在 BF16 权重上硬挂 DFlash2（PRO 6000 / DGX Spark）**：96 GB / 128 GB 上 BF16 权重已占去大半空间，官方配方仅在 FP8 与 NVFP4 上放行 DFlash2；H200/B200/B300 上同样建议配合 FP8 或 NVFP4 使用。
4. **不要把 DFlash2 配到 16 GB 分页专家上**：分页专家每层只有 32 个常驻槽，而 DFlash2 一次验证 8 个位置最多触发 $8 \times 8 = 64$ 个专家，必然爆槽并打断 CUDA Graph。

> **回到主线**：显存紧、跨平台或追求零额外维护时直接用内置 NEXTN 3/1/4；手握 NVIDIA FP8/NVFP4 显卡、想在真实对话下把单流推上 320.3 tok/s、32 并发推上 1,757.2 tok/s 时，从源码构建并上 DFlash2 + 默认 Marlin，长 prompt 重负载再切 `flashinfer_cutlass`。

---

# 第 6 章 · 异构硬件配方：AMD MI350X/MI355X、真武 PPU（M890/810E）与昇腾 NPU（A5/A3）

Qwen4-35B-A3B 在 SGLang Day-0 就覆盖了四家硬件栈。非 NVIDIA 平台有三个共同特征：**全部仅支持内置 MTP 投机（不含 DFlash2）**、**均依赖各自专用镜像或 PR 分支**、**各自有一个不读文档必踩的启动细节** [[5]](https://github.com/sgl-project/sglang/blob/13e05b5/docs/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.mdx) [[10]](https://github.com/sgl-project/sglang/blob/13e05b5/docs/src/snippets/configs/Qwen/qwen4.jsx)。

![非 NVIDIA 三平台：AMD 走 AITER、真武走 SAIL、昇腾 A5 走 CANN](assets/26-qwen4-35b-a3b-deploy/fig-08.svg)

## 6.1 AMD Instinct MI350X / MI355X（gfx950）

AMD 侧已发布专用 ROCm 镜像 `lmsysorg/sglang-rocm:v0.5.23-rocm10-mi35x-Qwen4`，覆盖 BF16 与 FP8 两个检查点。和 NVIDIA 配方相比有四处关键差别：

1. **全栈 AITER 环境变量与后端**：必须同时打开 `SGLANG_USE_AITER=1`、`SGLANG_USE_AITER_UNIFIED_ATTN=1`、`AITER_FLYDSL_FORCE=1`、`AITER_ONLINE_TUNE=0`、`SGLANG_MAMBA_SSM_DTYPE=bfloat16` 与 `HSA_COREDUMP_PATTERN=/dev/null`，命令行指定 `--attention-backend aiter` 和 `--linear-attn-verify-backend aiter`。如果手头有针对 Qwen4 BF16 MoE 形状预调好的 FMOE 调优表与 FlyDSL 缓存，用 `AITER_CONFIG_FMOE` 和 `FLYDSL_RUNTIME_CACHE_DIR` 指过去可避免在线默认内核波动。
2. **投机算法写作 `EAGLE` 而非 `NEXTN`**：底层仍是加载模型自带的 MTP 权重（3 步 / top-k 1 / 4 草稿），但 MI35x 配方用的是 `--speculative-algorithm EAGLE`。
3. **显式限并发 32 并关 RadixCache**：配合 `--max-running-requests 32 --cuda-graph-config '{"decode":{"backend":"full","max_bs":32}}' --disable-radix-cache --context-length 262144`（上下文封顶 262K）；若业务有大量公共前缀可去掉 `--disable-radix-cache` 再测。
4. **必须从空目录（如 `/tmp`）启动**：如果当前工作目录里恰好有 `aiter/` 或 `sglang/` 源码目录，Python 导入会遮蔽镜像里编译好的二进制包。Docker 启动需按 ROCm 规矩挂载 `--device=/dev/kfd --device=/dev/dri --group-add video --cap-add=SYS_PTRACE --security-opt seccomp=unconfined --ipc=host`。

AMD MI355X 容器内启动示例（在 `/tmp` 下执行）：

```bash
cd /tmp
SGLANG_USE_AITER=1 \
SGLANG_USE_AITER_UNIFIED_ATTN=1 \
AITER_FLYDSL_FORCE=1 \
AITER_ONLINE_TUNE=0 \
SGLANG_MAMBA_SSM_DTYPE=bfloat16 \
HSA_COREDUMP_PATTERN=/dev/null \
sglang serve \
  --model-path Qwen/Qwen4-35B-A3B \
  --trust-remote-code \
  --tp 1 \
  --attention-backend aiter \
  --linear-attn-verify-backend aiter \
  --speculative-algorithm EAGLE \
  --speculative-num-steps 3 \
  --speculative-eagle-topk 1 \
  --speculative-num-draft-tokens 4 \
  --max-running-requests 32 \
  --cuda-graph-config '{"decode":{"backend":"full","max_bs":32}}' \
  --disable-radix-cache \
  --context-length 262144 \
  --reasoning-parser auto \
  --tool-call-parser auto \
  --host 0.0.0.0 \
  --port 30000
```

## 6.2 真武 PPU（M890 144 GB / 810E 96 GB）

真武 PPU 走已准备好的 SAIL 宿主机环境 + 专用镜像 `egslingjun-registry.cn-wulanchabu.cr.aliyuncs.com/egslingjun-tmp/sglang:sail-qwen4-35b-a3b-ppu2.2.1`，单卡 `--tp-size 1` 即可运行：

- **验证矩阵与精度实测**：BF16 在 M890 与 810E 两张卡上均已通过验证，GSM8K 5-shot（`temperature = 0`）实测均为 **96.51%**；FP8 检查点目前仅在 **M890** 上通过验证，810E FP8 处于待验证禁用状态。
- **关键开关**：环境变量设置 `SGLANG_JIT_DEEPGEMM_PRECOMPILE=0` 与 `SGLANG_SAIL_PLA_CUDA=1`，注意力后端用 `--attention-backend fa3`，投机走 `--speculative-algorithm NEXTN`（3/1/4）。

真武 PPU M890（BF16 或 FP8）容器内启动命令：

```bash
SGLANG_JIT_DEEPGEMM_PRECOMPILE=0 \
SGLANG_SAIL_PLA_CUDA=1 \
sglang serve \
  --model-path Qwen/Qwen4-35B-A3B-FP8 \
  --trust-remote-code \
  --tp-size 1 \
  --attention-backend fa3 \
  --speculative-algorithm NEXTN \
  --speculative-num-steps 3 \
  --speculative-eagle-topk 1 \
  --speculative-num-draft-tokens 4 \
  --reasoning-parser auto \
  --host 0.0.0.0 \
  --port 30000
```

## 6.3 华为昇腾 NPU（Ascend 950PR/DT A5 已验证 / A3 进行中）

昇腾目前没有 Day-0 成品镜像，必须按源码流程把 **SGLang PR `#55182`（Qwen4 Day-0）+ PR `#54155`（NPU 适配）** 合并到一个本地分支（两份 PR 存在冲突需人工解决），再额外编译安装 **`sgl-kernel-npu` PR `#1134`**（官方验证基线为 CANN 9.2.0、PyTorch 2.13、Triton-Ascend 3.6.0；A3 系列仍依赖未上游化改动，进展见 Issue `#55298`） [[5]](https://github.com/sgl-project/sglang/blob/13e05b5/docs/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.mdx) [[12]](https://github.com/sgl-project/sglang/issues/55298)。

A5 上两条已验证配方（均带 `--json-model-override-args '{"language_model_only": true}'` 裁掉视觉塔、走 NPU UVA PLE 查找、限制 `--context-length 16384 --disable-radix-cache`）：

- **A5 单卡 FP8 + NEXTN**：设 `SGLANG_NPU_ARCH35_REQUANT_BLOCK_FP8=1`，`--tp-size 1 --device npu --attention-backend ascend`。
- **A5 双卡 BF16 + NEXTN**：设 `HCCL_OP_EXPANSION_MODE=AIV`、`HCCL_SOCKET_IFNAME=lo`、`GLOO_SOCKET_IFNAME=lo`、`HCCL_BUFFSIZE=400`，走 `--tp-size 2 --attn-dp-size 2 --enable-dp-lm-head --device npu --attention-backend ascend`。

另外留意第 2 章源码 `models/qwen4_exp_mtp.py` L129–140：在 NPU 上如果主模型是量化版而 MTP 头是非量化版，`_npu_quant_context()` 会自动覆写 `SGLANG_DEEPEP_BF16_DISPATCH=True` 与 `DEEP_NORMAL_MODE_USE_INT8_QUANT=False`，避免 MTP 头掉进 INT8 量化路径导致接受率崩塌。

> **回到主线**：非 NVIDIA 三平台已经都有可复现的 Day-0 落地路径，核心是认清各自的专属后端与命名差异——AMD 用 AITER + `EAGLE` 且从 `/tmp` 启动，真武用 SAIL + `fa3` + `NEXTN`，昇腾 A5 需手动合两份 PR + 编译 `sgl-kernel-npu` 并按 FP8 TP1 或 BF16 TP2+DP2 部署。

---

# 第 7 章 · 推理接入实战：原生 `Qwen4Tokenizer`、思考分流、XML 严格工具调用与采样参数

把服务拉起来只是走完一半。Qwen4-35B-A3B 在分词器、思考标记和工具调用格式上都做了破坏性升级，如果客户端还沿用 Qwen3 或通用 OpenAI 模板，轻则思考内容混进正文、多轮 Agent 丢历史思维链，重则工具参数里的字符串 `"null"` 或 `"123"` 被错误转型、代码里的 XML 片段被误判成工具调用。

## 7.1 原生 `Qwen4Tokenizer` 与 `tokenizer-compat/` 的区别

Qwen4 检查点自带原生的 `Qwen4Tokenizer`（基于 `tiktoken`），这也是所有配方都强制要求 **`--trust-remote-code`** 的原因 [[5]](https://github.com/sgl-project/sglang/blob/13e05b5/docs/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.mdx)。和传统“先 Jinja 拼长字符串再送分词器”不同，原生 `Qwen4Tokenizer` **直接在 token ID 空间构造对话提示**。这样带来的安全性收益很直接：即便用户输入或网页抓取结果里出现了字面量 `<think>`、`</think>` 或 `<tool_call>`，它们只会被编码为普通文本 token，**绝对不会变成控制 token**，从根源上堵住了提示词里的控制符注入。

模型仓库的 `tokenizer-compat/` 目录下也附带了一份传统 Jinja 聊天模板，仅用于向后兼容旧工具链，且有明确已知差异：它只在连续工具返回全为纯文本且都带合法 `tool_call_id` 时才按调用顺序重排，遇到多模态返回或缺失/未知 ID 则保持输入原序，且不回退旧 `id` 字段；即便渲染出的字符串完全一致，切出的 token ID 仍可能与原生 `Qwen4Tokenizer` 有偏差。在 SGLang 里一律坚持默认加载原生 `Qwen4Tokenizer` 即可。

## 7.2 为什么必须用 `qwen4` 思考解析器及四档 `reasoning_effort`

Qwen4-35B-A3B **默认开启思考模式**（`reasoning_effort = "high"`，`preserve_thinking = True`）。启动参数传 `--reasoning-parser auto` 会自动解析到专用的 `qwen4` 解析器，把思维链分流到 `message.reasoning_content`；**千万不要手填 `qwen3` 或 `qwen3-thinking`**，原因有三点 [[5]](https://github.com/sgl-project/sglang/blob/13e05b5/docs/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.mdx)：

1. **`</think>` 在 Qwen4 词表里是 special token**：专用 `qwen4` 解析器会自动替你强制 `skip_special_tokens=False`，确保 `</think>` 在解析前不会被解码器悄悄剥掉；旧解析器若跳过 special token，整段思考和答案会粘成一坨。
2. **生成提示词已经预开了思考块**：模型输出本身永远不会先吐 `<think>`。遇到简单问题时模型甚至可以首 token 直接输出 `</think>` 跳过思考，此时 `reasoning_content` 为空、答案正常落在 `content`。
3. **只有 `</think>` 能结束思考**：模型在推理草稿里讨论字面量 `<tool_call>` 或 `<think>` 时，不会被误判成提前离开思考区。

请求级思考深度支持四档 `reasoning_effort`（可放请求顶层，也可放 `chat_template_kwargs`）：

| Qwen4 档位 | 适用任务 | 同时接受的 OpenAI 兼容别名 |
|---|---|---|
| `xhigh` | 复杂推理、质量优先任务 | `max`、`ultra` |
| `high` | 常规任务（**默认**） | `medium` |
| `low` | 快速响应、最少思考 | `minimal` |
| `off` | 完全关闭思考 | `none` |

关闭思考有三种写法：`reasoning_effort="off"`、`chat_template_kwargs={"enable_thinking": False}` 或顶层 `thinking={"type": "disabled"}`。**每次请求只选一种写法，不要混传**——SGLang 会先合并默认值再交叉校验 `enable_thinking` 与 `chat_template_kwargs.reasoning_effort`，如果解析出 `enable_thinking: False` 却同时带着 `reasoning_effort: "high"`，请求会被直接拒绝报错。另外在多轮 Agent 对话里，`preserve_thinking` 默认为 `True`，务必把上一轮的 `reasoning_content`（或 Anthropic 兼容 `/v1/messages` 的 `thinking` 块）随 `assistant` 消息原样回传，否则模型下一轮就看不到自己先前的推理链；只有明确不想在上下文中续传历史思维链时，才传 `chat_template_kwargs={"preserve_thinking": False}`。

## 7.3 原生 XML 工具调用解析器（`--tool-call-parser auto` / `qwen4`）的五项生产级护栏

Qwen4 使用原生 XML 工具调用格式，而不是把整段参数塞进脆弱的 JSON 字符串里转义：

```text
<tool_call>
<function=get_weather>
<parameter=location>
Beijing
</parameter>
<parameter=unit>
celsius
</parameter>
</function>
</tool_call>
```

SGLang 的专用 `qwen4` 工具解析器（与 `--tool-call-parser auto` 等价）在生产可用性上做足了五项护栏 [[5]](https://github.com/sgl-project/sglang/blob/13e05b5/docs/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.mdx)：

1. **流式与非流式共用单一按行扫描器**：标签只有独占一行时才算结构标记，所以参数值或正文里出现的代码/XML 片段（比如 `<parameter=...>` 或 `</tool_call>` 嵌在代码字符串行内）保持纯文本不误触发；整段调用在闭合行到达时一次性完整发出。
2. **JSON schema 感知参数解码**：解析器会对照工具声明里的类型联合、`enum`/`const`、`anyOf`/`oneOf`/`allOf` 和本地 `$ref` 解码参数值。特别地，**声明为纯 `type: "string"` 的参数原样保留字面文本**，不会把用户传的字符串 `"null"` 或 `"123"` 擅自转成 JSON `null` 或整数 `123`。非 strict 工具遇到类型不匹配时回退为原始字符串而不直接拒掉。
3. **XGrammar 结构标签支持全套 `tool_choice` 与并行调用**：`"auto"`、`"none"`、`"required"`、指定函数名与 `parallel_tool_calls` 全部支持。在 `"required"` 与指定函数名下，XGrammar 约束生成严格贴合 Qwen4 原生 XML（无参调用不插空行，参数无需死守声明顺序）。
4. **`strict: true` 严格工具**：即便在 `tool_choice="auto"` 下，只要单个工具声明了 `"strict": true`，就会套用同一套 XGrammar 语法——必填参数恰好出现一次、值满足 schema、解码通过校验才返回（当必填字段数超出语法大小预算时自动退回按 schema 声明顺序约束）。
5. **轻伤自愈、重伤 Fail-Closed**：遇到不丢信息的轻微闭合笔误（例如漏写一行 `</parameter>` 或拼成 `</parameter1>`），解析器自动修复并返回合法调用；遇到未闭合或无法恢复的 `<tool_call>` 块，**绝不把半截 XML 漏进 `content` 污染前端**——如果是被 `max_tokens` 截断，保持 `finish_reason="length"` 并只返回截断前的正文；如果是模型自行结束却吐坏了标签，返回明确的类型错误 `incomplete_tool_call` 或 `malformed_tool_call`（HTTP 500 或流式错误事件），方便上层编排器捕获重试。

## 7.4 官方两套采样参数与 Python 调用示例

Qwen 团队明确区分思考模式与非思考模式的采样配置，直接写进代码里省得来回翻 [[5]](https://github.com/sgl-project/sglang/blob/13e05b5/docs/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.mdx)：

| 采样参数 | 传递方式（OpenAI Python SDK） | 思考模式（默认 `high` / `xhigh` / `low`） | 非思考模式（`reasoning_effort="off"`） |
|---|---|---|---|
| `temperature` | 顶层字段 | **1.0** | **0.7** |
| `top_p` | 顶层字段 | **0.95** | **0.80** |
| `top_k` | `extra_body={"top_k": 20}` | **20** | **20** |
| `min_p` | `extra_body={"min_p": 0.0}` | **0.0** | **0.0** |
| `presence_penalty` | 顶层字段（0–2 抑制复读） | **0.0** | **1.5** |
| `repetition_penalty` | `extra_body={"repetition_penalty": 1.0}` | **1.0** | **1.0** |

注意两条业务调优经验：第一，`max_tokens` 是**思考 token + 最终答案的合计上限**，在默认思考模式下如果只给 256 或 512，生成常常在 `</think>` 之前耗尽额度，导致 `content` 为空而半截思路落在 `reasoning_content`；第二，在多轮 Agent 编排里，盲目把 `reasoning_effort` 降到 `low` 或 `off` 未必缩短总耗时——单轮变快了，但工具参数出错和重跑轮数增加后，端到端时间反而拉长。

带多轮 `preserve_thinking` 与 `strict: True` 工具调用的最小可运行客户端片段（`model` 必须与服务端启动的真实仓库名一致，例如 `Qwen/Qwen4-35B-A3B-FP8` 或 `RadixArk/Qwen4-35B-A3B-NVFP4`）：

```python
import json
from openai import OpenAI

client = OpenAI(base_url="http://localhost:30000/v1", api_key="EMPTY")
MODEL = "Qwen/Qwen4-35B-A3B-FP8"

tools = [{
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather for a location",
        "strict": True,
        "parameters": {
            "type": "object",
            "properties": {
                "location": {"type": "string"},
                "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
            },
            "required": ["location"],
            "additionalProperties": False,
        },
    },
}]

messages = [{"role": "user", "content": "What is the weather in Beijing?"}]
resp = client.chat.completions.create(
    model=MODEL,
    messages=messages,
    tools=tools,
    tool_choice="auto",
    reasoning_effort="high",
    temperature=1.0,
    top_p=0.95,
    presence_penalty=0.0,
    extra_body={"top_k": 20, "min_p": 0.0, "repetition_penalty": 1.0},
)
msg = resp.choices[0].message
print("Reasoning:", getattr(msg, "reasoning_content", None))
print("ToolCalls:", [(tc.function.name, tc.function.arguments) for tc in (msg.tool_calls or [])])
```

> **回到主线**：客户端接入 Qwen4 的成败全在四处细节——永远让服务端加载原生 `Qwen4Tokenizer`、始终用 `--reasoning-parser auto` / `--tool-call-parser auto` 对接专用 `qwen4` 解析器、多轮对话回传 `reasoning_content`，以及严格按思考/非思考两套推荐采样参数切换 `presence_penalty`（0.0 vs 1.5）。

---

# 第 8 章 · 上线验收、启动日志逐行核对与高频排障表

任何部署方案，在没跑通离线账本、没核对完启动日志、没过一次流式思考+工具调用冒烟之前，都不算真正上线。本章把 `26-qwen4-35b-a3b-deploy` 目录里的离线脚本、上线日志核对点和 7 个典型故障排障收拢成一张可直接照做的检查表。

## 8.1 离线核账、单测与端到端冒烟

在本地或无 GPU 跳板机上，先用 `plan.py` 算一遍显存账并生成对应卡型的启动命令，再跑通 12 个单元测试确认本地脚本完好：

```bash
cd 26-qwen4-35b-a3b-deploy
python3 -m unittest test_plan -v
python3 plan.py --gpu h200 --quant fp8 --strategy mtp
python3 plan.py --gpu rtx-pro-6000 --quant nvfp4 --strategy dflash2
python3 plan.py --gpu rtx5090 --quant nvfp4 --strategy mtp
python3 plan.py --gpu dgx-spark --quant bf16 --strategy mtp
python3 plan.py --cookbook
```

服务拉起后，用同目录下的 `smoke.py` 和 `bench.sh` 完成三步验收：

1. **思考模式 + 思考分流检查**：确认 `reasoning_content` 非空、`content` 不含残留 `</think>`。
2. **非思考模式检查**：传 `reasoning_effort="off"` 搭配 `temperature=0.7, top_p=0.80, presence_penalty=1.5`，确认 `reasoning_content` 为空、答案直出。
3. **严格工具调用 + 压测**：确认 XML 解析成结构化 `message.tool_calls`，再用 `bench.sh` 跑 `c=1` 与 `c=8` 吞吐记录实际 `Accept length`、TTFT 与 TPOT，对照第 4–5 章基线判断是否达标。

## 8.2 启动日志 7 行必查清单

服务打印 `The server is fired up and ready to roll!` 之前，把启动日志往上翻，按顺序核对这 7 行关键信号：

| 核对项 | 期望日志信号 / 数值 | 异常时的直接含义 |
|---|---|---|
| 1. 页粒度强锁 | `Setting page size to 64 for compressed QSA` | 未出现说明未识别到压缩 QSA 配置或走错模型类 |
| 2. PLE 放置与后端 | 看到 `Qwen4ExpPinnedHostEmbedding`（卸主机 / `file`）或留 GPU 显存增长 ~19.07 GiB | 5090 未见卸载必 OOM；DGX Spark BF16 未见 `file` 必撑爆统一内存 |
| 3. QSA Indexer 精度 | `qsa_indexer_dtype=fp8_e4m3` 已生效，无回退 BF16 警告 | SM80/89 上会直接启动报错，需去掉该参数 |
| 4. GDN 后端与状态精度 | `linear_attn_prefill_backend=flashinfer`、`mamba_ssm_dtype=bfloat16` | 若掉回 `float32`，单槽从 31.55 MiB 涨到 61.55 MiB，并发直接减半 |
| 5. 两池容量汇报 | `KV Cache is allocated` 与 Mamba/PLE 状态池槽位数均符合 `plan.py` 数量级 | 若状态槽远小于目标并发 × $(S+D)$，需调大 Mamba 比例或关 Radix |
| 6. 投机头加载 | NEXTN 显示 3/1/4 规格，或 DFlash2 显示加载 `Qwen4-35B-A3B-Dflash2` 且 `block_size=8` + `block_verification` | DFlash2 报错缺少隐状态捕获时说明镜像版本偏旧，需源码构建 |
| 7. CUDA Graph 捕获 | 看到 decode CUDA Graph 捕获完成，且未出现 `cuda-graph-backend-decode disabled` | decode 图被关掉（如 16 GB 设为 30 常驻专家）会导致解码速率跌到五分之一 |

## 8.3 7 个高频故障排障速查表

| 故障现象 / 报错信息 | 根因定位 | 精准处置 |
|---|---|---|
| `ValueError: --qsa-indexer-dtype fp8_e4m3 requires a CUDA SM90/SM100/SM120 GPU` | 在 Ampere（A100）或 Ada（4090/L40S）上传了 FP8 Indexer | 删掉 `--qsa-indexer-dtype fp8_e4m3`，回退 BF16 索引（每 token 仅多 320 B） |
| `ValueError: Qwen4-Exp does not support --enable-unified-memory yet` | 在 DGX Spark 或普通主机误加了 `--enable-unified-memory` | 移除该参数；DGX Spark BF16 改用 `--ple-offload-backend file --mem-fraction-static 0.70` |
| `ValueError: Qwen4-Exp PD with MORI requires --pp-size 1` | PD 分离走 MORI 传输同时开了流水线并行 | 改 `--pp-size 1`（35B-A3B 单卡或 TP2 足够，无需 PP），或换传输后端 |
| RTX 5090 跑 MTP 在加载后或首个长请求时 OOM | 忘了 `--ple-offload-embedding`，或忘了 `--disable-radix-cache` 与 `--chunked-prefill-size 512` | 严格套用 §4.3 的 5090 MTP 参数，并核对宿主机空闲 RAM ≥ 25 GiB |
| 开启 DFlash2 启动失败，提示模型未捕获所需辅助隐状态 | `lmsysorg/sglang:qwen4` 早期镜像未包含 Qwen4 DFlash hidden-state capture 提交 | 按 PR `#55182` 或最新 `main` 源码 `pip install -e "python"` 重构环境 |
| AMD MI35x 启动报 `ImportError` 或找不到 AITER 编译符号 | 工作目录下存在 `aiter/` 或 `sglang/` 源码夹遮蔽了已安装包 | `cd /tmp` 或其他空目录后再执行 `sglang serve` |
| 16 GB 分页专家跑起来只有 13–20 tok/s | `--paged-experts-num-resident` 设成了 30（或更低）导致 NEXTN 4 位置校验爆槽、关了 decode CUDA Graph | 提到 `--paged-experts-num-resident 32` 并保持 decode CUDA Graph 开启；确认宿主机 RAM ≥ 64 GiB |
| 思考模式下 `message.content` 返回空字符串或 `None` | `max_tokens` 给太小，思考阶段把额度花光了还没吐 `</think>` | 调大 `max_tokens`（Agent 场景建议 ≥ 4096），客户端同时打印 `reasoning_content` 排查 |

> **回到主线**：上线前按 `plan.py` 算清两池、按 7 行启动日志确认 `page_size=64` 与 CUDA Graph 生效、再用 `smoke.py` 跑通思考分流与 XML 严格工具调用，就能把 90% 的首日部署事故拦在流量接入之前。

---

# 第 9 章 · 诚实清单、参考文献与修订记录

## 9.1 诚实清单（哪些已实测核对，哪些是离线估算或上游待验）

为了不让离线算例和真机数据混为一谈，本章把所有边界逐项摊开：

1. **离线估算 vs 上游实测**：第 3 章的双池平衡比、第 4.1 节的 16 组显存容量与并发上限均由 `26-qwen4-35b-a3b-deploy/plan.py` 基于 `config.json` 与 safetensors 文件头真实字节离线推算得出，未在每一款显卡上逐台实机压测；第 4.3、4.5、5.2、6.2 节引用的吞吐（204.17 / 199.75 / 248.74 / 320.3 / 1,167.8 / 1,757.2 / 98–99 tok/s）、峰值显存（46.89 / 27.86 / 27.72 / 12.25 GiB）与 GSM8K 精度（96.51%）全部直接取自 SGLang 官方 Cookbook `Qwen4-35B-A3B.mdx`（2026-12-11 核对），未自行增删改写。
2. **16 GB 分页专家未在物理 16 GB 显卡上完成实机验证**：Cookbook §2.8 的 98–99 tok/s 与 12.25 GiB VRAM 数据是在一张 96 GB RTX PRO 6000（宿主机 499 GB RAM、无容器内存限额）上运行 16 GB 配方测得的，且容器内存占用达 60.87 GiB，能否在严格 16 GB VRAM + 64 GB RAM 物理机上稳定长跑仍待上游与社区实测确认。
3. **DFlash2 镜像滞后于源码**：`qwen4.jsx` 明确注明 DFlash2 依赖 Qwen4 DFlash 隐状态捕获提交，尚未打入早期公开的 `lmsysorg/sglang:qwen4` 镜像；DFlash2 草稿体积在 `plan.py` 中采用 1.2 GB（1.12 GiB）保守占位估算。
4. **合成基准与真实负载的接受率偏差**：Cookbook §2.7 的 8K/1K 基准采用 `--dataset-name random-ids` 合成提示，容易诱发重复输出从而抬高投机接受长度（3.30–3.49）；真实业务请以 §5.2 ShareGPT 数据或自有流量压测为准。
5. **硬件待办与 HiCache 限制**：华为昇腾 A3 配方与真武 PPU 810E FP8 配方截至 2026-12-11 仍未完成验证；SGLang HiCache 在混合 GDN 模型上的既有约束（见 SGL-24 §8.1）在 Qwen4-35B-A3B 上同样需要注意，且 `qwen4.jsx` 已将 HiCache 明确排除在 16 GB 分页专家之外。

## 9.2 参考文献

- [[1]](https://huggingface.co/Qwen/Qwen4-35B-A3B) Hugging Face — `Qwen/Qwen4-35B-A3B`（BF16 检查点、`config.json` @ `c93e56b887`、safetensors 文件头与官方 README，2026-12-03）
- [[2]](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) Hugging Face — `Qwen/Qwen4-35B-A3B-FP8`（官方 FP8 检查点，仅路由专家/MTP/PLE 量化，总 60.16 GB）
- [[3]](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) Hugging Face — `RadixArk/Qwen4-35B-A3B-NVFP4`（NVFP4 路由专家 + FP8 PLE，总 46.86 GB）
- [[4]](https://github.com/sgl-project/sglang/blob/13e05b5/python/sglang/srt/arg_groups/model_overrides/qwen4_exp.py) SGLang 源码 — `python/sglang/srt/arg_groups/model_overrides/qwen4_exp.py`（提交 `13e05b5`，启动强配钩子）
- [[5]](https://github.com/sgl-project/sglang/blob/13e05b5/docs/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.mdx) SGLang Cookbook — `Qwen4-35B-A3B.mdx`（硬件配置、8K/1K 实测、16 GB 分页专家、推理/工具/采样指南）
- [[6]](https://github.com/vllm-project/recipes/blob/main/models/Qwen/Qwen4-35B-A3B.yaml) vLLM Recipes — `models/Qwen/Qwen4-35B-A3B.yaml`（对照 NVFP4 主 KV 与 PLE UVA 卸载策略）
- [[7]](https://github.com/sgl-project/sglang/blob/13e05b5/python/sglang/srt/models/qwen4_exp.py) SGLang 源码 — `python/sglang/srt/models/qwen4_exp.py`（PLE 卸载 Triton gather、`file` mmap、QSA `alt_stream` 重叠与 Breakable CUDA Graph）
- [[8]](https://github.com/sgl-project/sglang/blob/13e05b5/python/sglang/srt/models/qwen4_exp_mtp.py) SGLang 源码 — `python/sglang/srt/models/qwen4_exp_mtp.py`（四路 HC `_fuse_residual_linear_shared` 多流 MTP 头）
- [[9]](https://github.com/sgl-project/sglang/blob/13e05b5/python/sglang/srt/configs/qwen4_exp.py) SGLang 源码 — `python/sglang/srt/configs/qwen4_exp.py`（`Qwen4ExpTextConfig` 与 `short_conv_state_shape`）
- [[10]](https://github.com/sgl-project/sglang/blob/13e05b5/docs/src/snippets/configs/Qwen/qwen4.jsx) SGLang Cookbook 配置矩阵 — `docs/src/snippets/configs/Qwen/qwen4.jsx`（全平台完整 CLI 标志、16 GB 分页、DFlash2 限制与验证标记）
- [[11]](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) Hugging Face — `RadixArk/Qwen4-35B-A3B-Dflash2`（块扩散投机草稿模型，`block_size=8`）
- [[12]](https://github.com/sgl-project/sglang/issues/55298) SGLang Issue `#55298` — 昇腾 NPU A3 Qwen4-35B-A3B 适配追踪
- [[13]](https://github.com/sgl-project/sglang/pull/55182) SGLang PR `#55182` — Qwen4 Day-0 模型与算子支持
- [[14]](https://github.com/sgl-project/sglang/pull/54155) SGLang PR `#54155` — 昇腾 NPU Qwen4 适配分支
- [[15]](https://github.com/sgl-project/sgl-kernel-npu/pull/1134) `sgl-kernel-npu` PR `#1134` — 昇腾 950PR/DT Qwen4 算子内核
- [[16]](https://github.com/sgl-project/sglang/releases/tag/v1.0.0) SGLang Release `v1.0.0`（2026-12 里程碑基线）
- [[17]](https://github.com/sgl-project/sglang/blob/13e05b5/python/sglang/cli/presets/Qwen--Qwen4-35B-A3B.json) SGLang CLI Presets — `Qwen--Qwen4-35B-A3B.json` / `FP8.json` / `RadixArk--Qwen4-35B-A3B-NVFP4.json`
- [[18]](24-qwen38-27b-deploy.md) 本系列 `SGL-24` — 《Qwen3.8-27B 与 Qwen3.5-35B-A3B 部署指南》（双池平衡配比公式、GDN 状态策略与 HiCache 已知限制）

## 9.3 修订记录

- **v2.0（2026-12-12）**：对标 `SGL-24` 全面重构并扩充至 9 章 8 图 18 文献——新增 11 模块 safetensors 精确拆账、四份 `qwen4_exp` 源码热路径走读（启动钩子、异步 PLE、`alt_stream` 重叠与多流 MTP）、2K–1M 完整双池平衡表、16 组全卡型离线估算、16 GB 分页专家 32 vs 30 常驻 CUDA Graph 5 倍悬崖拆解、Marlin vs `flashinfer_cutlass` 选型、AMD/真武/昇腾三平台异构配方、原生 `Qwen4Tokenizer`/思考解析器/XML 严格工具调用、7 行启动日志清单与 8 条高频排障表；同步将 `plan.py` 的 DFlash2 标志对齐至上游 `--speculative-dflash-block-size 8`。
- **v1.0（2026-12-11）**：首版发布（5 章 4 图），给出三档检查点拆账、基础显存公式与 `plan.py` 离线规划器。
