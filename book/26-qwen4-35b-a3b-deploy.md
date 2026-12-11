# SGL-26｜实战｜Qwen4-35B-A3B：NVFP4、PLE 放置与 DFlash2 投机部署

> **主张（一句话结论）**：在 SGLang 主干 `13e05b5`（发行版 `v1.0.0` 及官方 `lmsysorg/sglang:qwen4` 镜像）下，部署 105.84 GiB 的 Qwen4-35B-A3B 第一决定是按显存容量把权重与 20.48B PLE n-gram 表拆到正确层级（96 GB 卡全留 GPU，32 GB 5090 卸 PLE 到主机 RAM，16 GB 实验性分页每层仅驻留 32/256 专家），第二决定是接受 SGLang“BF16 主 KV + FP8 Indexer（强制 `page_size=64`）+ BF16 GDN 状态”的组合并据此在内置 MTP（NEXTN 3/1/4）与外挂块扩散 DFlash2 之间选型。
>
> **阅读地图**：第 1 章给出 Qwen4-35B-A3B 的三档 checkpoint 实测字节，并和 vLLM 逐项对照四处实现分叉；第 2 章拆开 SGLang 的默认覆盖逻辑、BF16 主 KV + FP8 Indexer 与 BF16 GDN 状态的双池平衡账；第 3 章按卡型（B300/B200/H200、RTX PRO 6000、DGX Spark、RTX 5090、16 GB 实验性分页）给出可复制命令并核对 Cookbook 实测吞吐；第 4 章比较内置 MTP 与外挂 DFlash2 的适用边界与 1,757.2 tok/s 的前提条件；第 5 章整理上线前核对清单、配套 CPU 规划器与冒烟压测脚本。
>
> **配套代码**：[26-qwen4-35b-a3b-deploy](../26-qwen4-35b-a3b-deploy)（含 `plan.py`、`test_plan.py`、`smoke.py`、`bench.sh`） · [Colab Notebook](../colab/26-qwen4-35b-a3b-deploy.ipynb)

---

# 第 1 章 · 先算权重拆账，再看 SGLang 与 vLLM 的四处分叉

Qwen4-35B-A3B（`Qwen/Qwen4-35B-A3B` 提交 `c93e56b887`，2026-12-03 发布）是 40 层混合架构，按 10 组“3 层 GDN 线性注意力 + 1 层 QSA 稀疏全注意力”排布（30 层 GDN + 10 层 QSA），MoE 每层 256 个路由专家激活 top-8 加 1 个共享专家（约 3B 激活参数），原生上下文 1,048,576 token，自带 1 层全注意力 MTP 投机头与 27 层视觉编码器 [[1]](https://huggingface.co/Qwen/Qwen4-35B-A3B)。

按 2026-12-11 对 Hugging Face 三个公开 checkpoint 的 safetensors 文件头实测拆解，模型字节数分成“GPU 主干（含 MoE 专家、注意力、视觉与 MTP）”与“第 2 层注入的 20.48B PLE n-gram 嵌入表”两块：

| checkpoint | 总大小 | GPU 主干 | PLE n-gram 表 | 量化覆盖 |
|---|---|---|---|---|
| `Qwen/Qwen4-35B-A3B`（BF16） | 105.84 GiB（113.65 GB） | 67.69 GiB | 38.15 GiB | 全 BF16 [[1]](https://huggingface.co/Qwen/Qwen4-35B-A3B) |
| `Qwen/Qwen4-35B-A3B-FP8` | 56.03 GiB（60.16 GB） | 36.95 GiB | 19.07 GiB | 仅 MoE 专家、MTP、PLE 为 FP8，其余 BF16 [[2]](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) |
| `RadixArk/Qwen4-35B-A3B-NVFP4` | 43.64 GiB（46.86 GB） | 24.57 GiB | 19.07 GiB | 主干专家 NVFP4 + PLE 表 FP8 [[3]](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) |

把同一模型放进 SGLang（主干 `13e05b5`，`v1.0.0` / `lmsysorg/sglang:qwen4`）和 vLLM（主干 `6f7845a`，`0.36` nightly / `vllm/vllm-openai:qwen4`），两家走出了四处明确不同的工程取舍。

![SGLang 与 vLLM 跑 Qwen4-35B-A3B 的四处关键分叉](assets/26-qwen4-35b-a3b-deploy/fig-01.svg)

| 维度 | SGLang（`13e05b5`） | vLLM（`6f7845a`） | 选型含义 |
|---|---|---|---|
| 主 KV cache | 保持 BF16（20 KiB/tok） | 原生 NVFP4（5.625 KiB/tok，3.556 倍压缩） | 单卡 1M 超长上下文优先看 vLLM；中小上下文与高并发看 SGLang |
| QSA Indexer | `--qsa-indexer-dtype fp8_e4m3`（320 B/tok），强制 `page_size=64` | FP8 压缩缓存（320 B/tok） | SGLang 的 RadixCache 粒度随之对齐 64 token |
| GDN 循环状态 | Cookbook 统一 `--mamba-ssm-dtype bfloat16`（31.55 MiB/槽） | 默认 `float32`（61.55 MiB/槽） | SGLang 每条并发请求省 30 MiB 状态池 |
| PLE n-gram 放置 | CUDA+BF16 默认卸；FP8/NVFP4 默认留 GPU，按显存显式开关 | 默认全卸 pinned host RAM（UVA），支持 SharedHost / Disk | SGLang 在 96 GB 卡把 PLE 留 GPU 避开 PCIe 往返 |
| 投机解码 | 内置 NEXTN 3/1/4 与外挂 DFlash2（block 8） | 内置 MTP `k=3` + `index_share_for_mtp_iteration` | 需要 300+ tok/s 单流或 1,700+ tok/s 并发时看 SGLang + DFlash2 |

> **回到主线**：权重拆成“GPU 主干 + PLE 表”两块之后，SGLang 和 vLLM 在主 KV 精度、GDN 状态精度和 PLE 放置上的分叉，决定了 SGLang 擅长 32 GB–96 GB 卡的中短上下文与高并发吞吐，而单卡 1M 长上下文的 KV 账则更偏重 vLLM。

---

# 第 2 章 · SGLang 默认覆盖与双池平衡账：BF16 主 KV + FP8 Indexer + BF16 GDN

读懂 SGLang 怎么跑 Qwen4，先看 `python/sglang/srt/arg_groups/model_overrides/qwen4_exp.py` [[4]](https://github.com/sgl-project/sglang/blob/13e05b5/python/sglang/srt/arg_groups/model_overrides/qwen4_exp.py)。模型加载前，该钩子自动做三件事：

1. **按精度和硬件决定 PLE 卸载（第 44–49 行）**：只要在 CUDA 上加载非量化 BF16 权重，就自动打开 `ple_offload_embedding=True`，把 38.15 GiB 的 n-gram 表放进主机内存；加载 FP8 或 NVFP4 时不自动卸载，由部署者按显存决定传 `--ple-offload-embedding` 还是 `--no-ple-offload-embedding`。
2. **强制 `page_size=64`（第 92–97 行）**：只要 QSA 启用压缩 Indexer（`indexer_compress_ratio=4`），引擎会把 `page_size` 钉死为 64（且校验不能传 1），否则直接报错退出。
3. **自动选择 QSA 与 GDN 后端**：Cookbook 在所有 NVIDIA 配方中统一显式指定 `--qsa-indexer-dtype fp8_e4m3`、`--linear-attn-prefill-backend flashinfer`、`--linear-attn-decode-backend flashinfer` 和 `--mamba-ssm-dtype bfloat16` [[5]](https://github.com/sgl-project/sglang/blob/13e05b5/docs/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.mdx)。

把 SGL-24 的“双池平衡账”套到 Qwen4-35B-A3B，两本账的精确单价如下（可由 `26-qwen4-35b-a3b-deploy/plan.py` 复算）：

- **状态池（按并发请求 × 槽数计）**：30 层 GDN 每层 32 个 V 头 × $128 \times 128$ 矩阵。用 `--mamba-ssm-dtype bfloat16` 时，30 层 SSM 占 30.00 MiB，30 层卷积状态（`conv_dim=8192`，`conv_k-1=3`，BF16）占 1.41 MiB，再加上第 1 层 PLE `short_conv` 状态（$8192 \times 9 \times 2\text{ B} = 144\text{ KiB}$），**单槽 31.55 MiB**；若改回 FP32 SSM，单槽增至 **61.55 MiB**。
- **KV 池（按 token 计）**：10 层 QSA、2 个 KV 头、头维 256，BF16 主 KV 为 $2 \times 10 \times 2 \times 256 \times 2 = 20,480\text{ B}$（20 KiB/tok）；FP8 压缩 Indexer 为 $10 \times 1 \times 128 \times 1 / 4 = 320\text{ B/tok}$。合计 **20,800 B/tok（20.3125 KiB/tok）**；TP2 切分 2 个 KV 头后，每卡降为 10,560 B/tok（10.3125 KiB/tok）。
- **双池平衡配比**：沿用 SGL-24 公式 $r = (S + D) \cdot \text{slot} / (L \cdot \text{kv})$。在典型 8K 进 1K 出（$L = 9216$）、`extra_buffer`（$S=5$）下：
  - 配内置 MTP（NEXTN 3/1/4，草稿 4 槽，$D=4$）：$r = 9 \times 31.55\text{ MiB} / (9216 \times 20.3125\text{ KiB}) \approx 1.55$；
  - 配外挂 DFlash2（block 8，$D=8$）：$r = 13 \times 31.55\text{ MiB} / (9216 \times 20.3125\text{ KiB}) \approx 2.24$；
  - RTX 5090 关 RadixCache（`radix_off`，$S=1$）配 MTP：$r \approx 0.86$。

反例也要提前说清：因为 SGLang 的主 KV 仍是 20 KiB/tok，单条 1,048,576 token 序列光主 KV 就要 **20.31 GiB**；如果 32 GB RTX 5090 不加 `--max-total-tokens 16384` 和 `--disable-radix-cache`，剩余 4.23 GiB 显存连一条 256K 请求都装不下，会直接 OOM。想在单卡 80 GB/96 GB 上并发跑多条 256K–1M 长序列，应把该业务路由到启用 NVFP4 KV 的 vLLM，而不是硬调 SGLang 的 `--mem-fraction-static`。

> **回到主线**：SGLang 用 BF16 GDN 把状态单槽压到 31.55 MiB、靠强制 `page_size=64` 接住 FP8 Indexer，但 20.3125 KiB/tok 的 BF16 主 KV 给单卡最大上下文画出了硬天花板。

---

# 第 3 章 · 按卡型分层放置：从 H200 / PRO 6000 到 RTX 5090 与 16 GB 实验性分页

硬件显存从 288 GB 到 16 GB 跨度 18 倍，SGLang 给出的应对办法不是一套参数通吃，而是**把 PLE n-gram 表和 MoE 路由专家按三级逐步往主机 RAM 与磁盘外移**（对应 Cookbook §2.5 PRO 6000、§2.6 RTX 5090、§2.8 16 GB 实验性分页） [[5]](https://github.com/sgl-project/sglang/blob/13e05b5/docs/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.mdx)。

![从 96 GB 到 16 GB 显存，SGLang 分三级把权重往主机与磁盘外移](assets/26-qwen4-35b-a3b-deploy/fig-04.svg)

各卡型单卡估算与启动要点（估算由 `plan.py` 产出，不代表真机实测）：

| 卡型 | 推荐精度与 PLE 放置 | 每卡权重 | 剩余两池（估算） | 关键开关 |
|---|---|---|---|---|
| B300 288G / B200 180G | BF16，默认卸 PLE（或留 GPU） | 67.69 GiB | 100+ GiB | FlashInfer GDN + `--qsa-indexer-dtype fp8_e4m3` + NEXTN 3/1/4 |
| H200 141G | BF16 自动卸 PLE（或 FP8 留 GPU） | 67.69 / 56.03 GiB | 50.90 / 62.56 GiB | BF16 主机需留 ≥40 GiB RAM；FP8 留 GPU 时 0 主机 PLE 占用 |
| RTX PRO 6000 96G | NVFP4 + `--no-ple-offload-embedding` | 43.64 GiB（+DFlash2 约 44.76 GiB） | 35.75–36.87 GiB | `--mem-fraction-static 0.85 --chunked-prefill-size 8192` |
| DGX Spark GB10 128G | BF16 走 `--ple-offload-backend file`；FP8 走主机卸载 | 统一内存 | `--mem-fraction-static 0.70`（BF16）/ `0.60`（FP8） | 统一内存机器不能把 38.15 GiB PLE 放 RAM，必须用 `file` mmap |
| RTX 5090 32G | NVFP4 + `--ple-offload-embedding` | 24.57 GiB | 4.23 GiB（`mem_frac=0.93`） | MTP 时必须 `--disable-radix-cache --max-total-tokens 16384 --max-running-requests 4 --cuda-graph-max-bs-decode 4` |
| 16 GB 实验性分页 | NVFP4 + 分页专家（每层 32/256 常驻）+ 卸 PLE | 实测 VRAM 12.25 GiB | 约 3–4 GiB | 容器内存需 ≥64 GiB（Cookbook 实测容器内存 60.87 GiB，含 24 GiB 专家后端） |

下面看 Cookbook §2.7 在 8,192 输入、1,024 输出、NEXTN 3/1/4、`c=1` 下的三档真实对比。把 PLE 从 GPU 移到主机 RAM，PRO 6000 的峰值显存从 46.89 GiB 降到 27.86 GiB（直省 19.03 GiB），而端到端吞吐只从 204.17 tok/s（平均接受长度 3.49）降到 199.75 tok/s（平均接受长度 3.37，差距 2.2%）；在同带宽（1,792 GB/s）但更高核心频率的 RTX 5090 32G 上，这套主机 PLE 配方在 27.72 GiB 峰值显存内跑到 **248.74 tok/s**、中位 TPOT **2.25 ms**、平均接受长度 3.30、TTFT **1.381 s** [[5]](https://github.com/sgl-project/sglang/blob/13e05b5/docs/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.mdx)。

![NVFP4 把 PLE 卸到主机后，RTX 5090 峰值显存 27.72 GiB 跑出 248.74 tok/s](assets/26-qwen4-35b-a3b-deploy/fig-02.svg)

RTX 5090 32GB（NVFP4 + PLE 卸载到主机 RAM + NEXTN 3/1/4）：

```bash
sglang serve --model-path RadixArk/Qwen4-35B-A3B-NVFP4 \
  --trust-remote-code --tp 1 \
  --qsa-indexer-dtype fp8_e4m3 \
  --linear-attn-prefill-backend flashinfer --linear-attn-decode-backend flashinfer \
  --mamba-ssm-dtype bfloat16 --ple-offload-embedding \
  --mem-fraction-static 0.93 --disable-radix-cache \
  --max-total-tokens 16384 --max-running-requests 4 --cuda-graph-max-bs-decode 4 \
  --speculative-algorithm NEXTN --speculative-num-steps 3 \
  --speculative-eagle-topk 1 --speculative-num-draft-tokens 4 \
  --reasoning-parser auto --tool-call-parser auto --host 0.0.0.0 --port 30000
```

DGX Spark 128GB 统一内存（BF16 必须走 `file` 后端，避免 38.15 GiB PLE 挤占统一内存池）：

```bash
sglang serve --model-path Qwen/Qwen4-35B-A3B \
  --trust-remote-code --tp 1 \
  --qsa-indexer-dtype fp8_e4m3 \
  --linear-attn-prefill-backend flashinfer --linear-attn-decode-backend flashinfer \
  --mamba-ssm-dtype bfloat16 --ple-offload-embedding --ple-offload-backend file \
  --mem-fraction-static 0.70 \
  --speculative-algorithm NEXTN --speculative-num-steps 3 \
  --speculative-eagle-topk 1 --speculative-num-draft-tokens 4 \
  --reasoning-parser auto --tool-call-parser auto --host 0.0.0.0 --port 30000
```

> **回到主线**：把 19.07 GiB 的 FP8 PLE 表卸到主机 RAM 几乎不掉端到端速度（204.17 → 199.75 tok/s），却让 RTX 5090 装得下全部 256 个 NVFP4 专家；再往下压到 16 GB 显存时，才需要启用实验性分页专家，并用 60.87 GiB 容器内存换取 98–99 tok/s 的可用解码速度。

---

# 第 4 章 · 投机解码二选一：内置 MTP（NEXTN）还是外挂 DFlash2

Qwen4-35B-A3B 在 SGLang 里有两条投机解码路线，二者不能同时开启，必须按显存余量与负载特征二选一：

1. **内置 MTP（`--speculative-algorithm NEXTN`，3 步 / topk 1 / 4 草稿 token）**：复用 checkpoint 自带的 1 层全注意力 MTP 权重，不额外下模型、不额外占权重显存，状态多占 $D=4$ 槽。Cookbook §2.7 在 8K 进 1K 出下测得平均接受长度 **3.30–3.49**（主机 PLE 3.37，GPU PLE 3.49），PRO 6000 上中位 decode **381.53–400.91 tok/s**，RTX 5090 上 248.74 tok/s 端到端。**适用**：RTX 5090 这类显存紧的卡、不愿管理第二份草稿权重的生产环境。
2. **外挂 DFlash2（`RadixArk/Qwen4-35B-A3B-Dflash2`，`--speculative-algorithm DFLASH`，块长 8 + `--speculative-use-block-verification`）**：块扩散并行草稿模型，一次提议 8 个 token（$D=8$ 槽），在 RTX PRO 6000（96 GB）上配合 Marlin W4A16 路由专家内核、PLE 留 GPU，Cookbook §2.5 的 ShareGPT（`temp=0.6`）实测吞吐从 `c=1` 的 **320.3 tok/s** 扩到 `c=8` 的 **1,167.8 tok/s**（3.65 倍）与 `c=32` 的 **1,757.2 tok/s**（5.49 倍） [[5]](https://github.com/sgl-project/sglang/blob/13e05b5/docs/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.mdx)。

![PRO 6000 上 NVFP4 加 DFlash2（Marlin）在 c=32 跑到 1,757.2 tok/s](assets/26-qwen4-35b-a3b-deploy/fig-03.svg)

PRO 6000 上启动 NVFP4 + DFlash2 的完整命令：

```bash
sglang serve --model-path RadixArk/Qwen4-35B-A3B-NVFP4 \
  --trust-remote-code --tp 1 \
  --qsa-indexer-dtype fp8_e4m3 \
  --linear-attn-prefill-backend flashinfer --linear-attn-decode-backend flashinfer \
  --mamba-ssm-dtype bfloat16 --no-ple-offload-embedding \
  --mem-fraction-static 0.85 --chunked-prefill-size 8192 \
  --speculative-algorithm DFLASH \
  --speculative-draft-model-path RadixArk/Qwen4-35B-A3B-Dflash2 \
  --speculative-num-draft-tokens 8 --speculative-draft-kv-cache-dtype bf16 \
  --speculative-use-block-verification \
  --reasoning-parser auto --tool-call-parser auto --host 0.0.0.0 --port 30000
```

注意三条边界，不要拿 1,757.2 tok/s 当所有场景的基线：
- **并发与状态池代价**：DFlash2 每条并发请求占 $5 + 8 = 13$ 个 GDN 槽（410.1 MiB/请求），RTX 5090 只有 4.23 GiB 剩余显存，强开 DFlash2 只会挤爆显存。
- **数据集与采样温度差异**：320.3 / 1,167.8 / 1,757.2 tok/s 测于 ShareGPT（`temp=0.6`），与 §3 的 8K 进 1K 出 `random-ids` 口径不同，二者不能直接相除算“DFlash2 比 MTP 快多少”。
- **版本与镜像约束**：DFlash2 与 `qwen4_exp` 的块校验内核还在高速迭代，务必使用 `lmsysorg/sglang:qwen4`（或含 `13e05b5` 之后提交的主干），不要在旧版 `v0.5.22` 里硬套参数。

> **回到主线**：显存紧或追求少维护一份草稿模型时用内置 NEXTN 3/1/4；显存充裕（≥80 GB）且追求高并发 ShareGPT / 对话吞吐时，再切到外挂 DFlash2 并留足每请求 13 个 GDN 状态槽的预算。

---

# 第 5 章 · 上线前核对清单与动手练习

## 5.1 动手练习（CPU 规划器 + GPU 冒烟与压测）

在本地 CPU 或 Colab 中运行 `26-qwen4-35b-a3b-deploy/plan.py` 与 `test_plan.py`：

```bash
cd 26-qwen4-35b-a3b-deploy
python3 -m unittest test_plan -v
python3 plan.py --gpu h200 --quant bf16 --strategy mtp
python3 plan.py --gpu rtx-pro-6000 --quant nvfp4 --strategy dflash2
python3 plan.py --gpu rtx5090 --quant nvfp4 --strategy mtp
python3 plan.py --cookbook
```

服务拉起后，先跑 `smoke.py` 检查 Qwen4 的三处解析细节，再跑 `bench.sh` 复现 8K 进 1K 出曲线：

```bash
python3 smoke.py --url http://127.0.0.1:30000
PORT=30000 CONC="1 4 8" ./bench.sh
```

## 5.2 上线前核对清单

1. **解析器与关思考**：启动时加 `--reasoning-parser auto --tool-call-parser auto`；业务端关思考统一传 `reasoning_effort="off"`（SGLang 同时兼容 `"none"`），用 `smoke.py` 确认 `content` 中不残留 `</think>`、`<tool_call>` 或 `<function=`。
2. **镜像与驱动**：确认镜像为 `lmsysorg/sglang:qwen4` 或 SGLang `>=1.0.0`（含 `13e05b5`），切勿使用 `v0.5.22`；CUDA 13 驱动就绪。
3. **PLE 内存预留**：开启 `--ple-offload-embedding` 时，宿主机/容器可用内存必须大于 PLE 字节（BF16 ≥ 42 GiB，FP8/NVFP4 ≥ 25 GiB）；统一内存设备（DGX Spark）加载 BF16 务必加 `--ple-offload-backend file`。
4. **不要覆盖 `page_size`**：压缩 QSA 已自动锁定 `page_size=64`，启动脚本里如果沿用了旧模板的 `--page-size 1`，请删掉。
5. **RTX 5090 并发封顶**：32 GB 卡配 MTP 时保留 `--disable-radix-cache --max-total-tokens 16384 --max-running-requests 4 --cuda-graph-max-bs-decode 4`，否则高并发瞬间 OOM。

> **回到主线**：上线前的全部检查项都落回两条主线——先确认 PLE 与专家按卡型放对位置、不触发主机或显存 OOM，再确认解析器与 `page_size=64` 没有被旧启动模板破坏。

---

# 诚实清单（边界与未实测项）

- **本地未真机起服**：本机无 Blackwell/Hopper GPU，`plan.py` 与 `test_plan.py` 全部在 CPU 上实跑通过（12/12 绿），吞吐与显存实测数均转引自 SGLang 官方 Cookbook（核对日期 2026-12-11）并已逐条标明口径。
- **DFlash2 草稿模型显存为估算**：`plan.py` 中对 `RadixArk/Qwen4-35B-A3B-Dflash2` 的草稿权重与缓冲按 1.2 GB 估算，上线前请以启动日志里的实际 `model_weights` 为准。
- **16 GB 分页专家仍属实验特性**：Cookbook 的 98–99 tok/s（12.25 GiB VRAM、60.87 GiB 容器内存）是在 PRO 6000 限配环境下测得，尚未在消费级 16 GB 卡全型号普测，且需 64 GB 以上主机内存支撑。
- **估算值不等价于实测**：`plan.py` 输出的“剩余两池”和“平衡配比容量”按 `CONTEXT_OVERHEAD_MIB = 900` 推导，真实服务还要扣去 CUDA Graph 捕获和临时激活显存。

# 修订记录

| 日期 | 版本 | 说明 |
|---|---|---|
| 2026-12-11 | v1.0 | 初版发布，锚定 Qwen4-35B-A3B（`c93e56b887`）与 SGLang 主干 `13e05b5`（`v1.0.0`），补齐 `26-qwen4-35b-a3b-deploy/` 规划器、单测、冒烟与压测脚本 |

# 参考文献

[1] Qwen. Qwen4-35B-A3B 模型卡与 config.json (`c93e56b887`). Hugging Face (2026-12-03) <https://huggingface.co/Qwen/Qwen4-35B-A3B>

[2] Qwen. Qwen4-35B-A3B-FP8 模型卡 (`96ea0a8503`). Hugging Face <https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8>

[3] RadixArk. Qwen4-35B-A3B-NVFP4 模型卡 (`b5e5f103d0`). Hugging Face <https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4>

[4] sgl-project/sglang. `arg_groups/model_overrides/qwen4_exp.py` (`13e05b5`). GitHub <https://github.com/sgl-project/sglang/blob/13e05b5/python/sglang/srt/arg_groups/model_overrides/qwen4_exp.py>

[5] SGLang Cookbook. Qwen4-35B-A3B 部署手册 (`13e05b5`). GitHub <https://github.com/sgl-project/sglang/blob/13e05b5/docs/cookbook/autoregressive/Qwen/Qwen4-35B-A3B.mdx>

[6] RadixArk. Qwen4-35B-A3B-Dflash2 草稿模型. Hugging Face <https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2>

---

上一章：[SGL-25｜专题｜Embedding 与 Rerank 服务：只有 prefill 的引擎怎么配](./25-embedding-rerank.md) · [目录](./README.md)
