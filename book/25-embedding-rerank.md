# SGL-25｜专题｜Embedding 与 Rerank 服务：只有 prefill 的引擎怎么配

> 🎯 **一句话结论**：在 SGLang 上起 embedding 和 rerank 服务，难点在起服参数，不在调度。引擎只替你做 2 个决定：编码器结构自动切 embedding 模式，Gemma 系自动关 radix cache 和分块；其余都要照文档手写，写错了要到第一条请求才报错。算力账和 vLLM 一样，精排 100 篇的在线算力是召回的 1274 倍，但 SGLang 文档给 Qwen3-Reranker 的命令关掉了 radix cache，共享前缀这部分收益默认拿不到。本篇的吞吐数字是 Roofline 估算加源码推导，没有在 GPU 上实测。
>
> **这篇文档解决什么问题**：RAG 系统里除了生成模型，还要跑把文本变成向量的 embedding 模型和给候选文档打分的 rerank 模型。SGLang 用同一个调度器服务它们，但 Qwen3-Embedding、bge-m3、bge-reranker-v2-m3、Qwen3-Reranker 这四类模型的起法各不相同，有的要加 `--is-embedding`，有的绝对不能加。本篇把每一种起法落到源码行号上，算清楚显存账、批预算权衡与一次查询的在线算力，并给出线上排障表和可复现的验证命令。

> 💡 **使用方式**：第 1 章讲 embedding 请求在调度器里怎么走。第 2–3 章是起服参数、缓存开关、显存账本与批预算权衡，只想把服务起起来的话看这两章和第 8 章。第 4 章算一步的时间、长短文档耗时和吞吐上限，第 5 章算召回和精排的在线算力以及共享前缀的实际折扣，第 6 章讲截维。第 7 章对照 vLLM，vLLM 侧的细节见 VLLM-26。第 8 章汇总生产排障表和真机验证步骤。

> 💻 **代码**：[25-embedding-rerank](../25-embedding-rerank)。`sim_pool.py` 有 4 个场景：`models` 列出六个模型的结构、池化方式和两家的起服参数；`ledger` 算一步的时间；`rerank` 算一次查询的在线算力；`mrl` 算截维后的存储，以及两家对 `dimensions` 的校验和声明方式。`pool_client.py` 是只用标准库的客户端，覆盖 `embed`、`search`、`rerank` 和压测，补上 SGLang 没有的 rerank 压测。16 个单测钉住参数量、起服参数、rerank 的 token 账，并让客户端对着本地假服务端核对两家的响应格式。`serve_pool.sh` 是真机实验，含 `--prefill-only-disable-kv-cache` 的起法。

## 导读：先给结论

1. **embedding 请求 prefill 完就结束**。调度器走 `is_generation` 为假的分支，最后一块 prefill 算完后补一个占位 token 0，请求随即结束。`sglang.bench_serving --backend sglang-embedding` 只报端到端延迟和吞吐，不报 TTFT、TPOT、ITL。
2. **Qwen3-Embedding 必须加 `--is-embedding`，Qwen3-Reranker 必须不加**。Qwen3-Embedding 的 `config.json` 写的是 Qwen3ForCausalLM，不加就按生成模型起。Qwen3-Reranker 靠生成模式算 yes 和 no 的概率，加了反而报错，还要配 `--chat-template`。bge 系列是 XLM-R 编码器，引擎自动切 embedding 模式。
3. **只有 Gemma 系会被自动关掉 radix cache 和分块**。bge 系列是双向注意力，文档命令手动加 `--disable-radix-cache --chunked-prefill-size -1`；Qwen3-Embedding 两样都按默认开着，H100 80 GB 上每块 8192 token。
4. **纯池化场景下活跃 KV 极小，不写 KV 省的是显存，不是时间**。8192 token 一步在 Qwen3-Embedding-0.6B 上只占 896 MiB 活跃 KV，默认的 `--mem-fraction-static` 会为几乎无复用的语料入库预留几十 GiB 冗余池。`--prefill-only-disable-kv-cache` 跳过 paged KV 的物理分配，但调度器准入账不变；满速下 KV 写入只占 H100 HBM 带宽的 1.4%。
5. **没有 decode 之后，批预算控制的是队头阻塞与激活峰值**。单步超过约 111 个 token 就进入算力区，调小 `--chunked-prefill-size` 几乎不降吞吐，却能把长文档对在线短查询的阻塞时间压低 2 到 4 倍。
6. **精排的在线算力是召回的上千倍**。一次查询带 100 篇 512 token 的候选，bi-encoder 在线 28.3 GFLOP，bge-reranker-v2-m3 要 36,050 GFLOP，差 1274 倍。Qwen3-Reranker 的共享前缀按 16 token 一块最多省 7,920 个 token（约 12.8%），但首步同批冷启会把实际收益拉低到约 11.3%，且前提是去掉文档命令里的 `--disable-radix-cache`。
7. **截维要先在 config 里声明**。请求带 `dimensions` 时，模型 config 里没有 `is_matryoshka` 或 `matryoshka_dimensions` 就直接拒绝。Qwen3-Embedding 的 `config.json` 两个都没有，起服时要加 `--json-model-override-args '{"is_matryoshka": true}'`。引擎在池化后先截维再做 L2 归一化，且不会验证模型是否真的训练过 MRL。

## 第 1 章 请求路径：prefill 完补一个占位 token 就结束

![embedding 请求 prefill 完补一个占位 token 就结束](assets/25-embedding-rerank/fig-01.svg)

### 1.1 调度器里的分支

embedding 请求和生成请求走同一个调度器。处理 prefill 结果时，`process_batch_result_prefill` 先看 `is_generation`（`srt/managers/scheduler_components/batch_result_processor.py:266`），embedding 和 reward 模型走 else 分支：把池化结果写进 `req.embedding`，如果这个请求的分块都算完了，就追加一个占位 token 0，调用 `update_finish_state` 把它标成结束（`:487`，注释是 “Dummy output token for embedding models”）。还有分块没算完的请求只把计数减一，下一步接着算。

这一分支绕开了采样器与 DetokenizerManager：请求不做整词表 softmax，Scheduler 直接把 `req.embedding` 通过 ZMQ 回传给 TokenizerManager 序列化返回。围绕 decode 的连续批交错与 CUDA Graph 在纯 `--is-embedding` 实例上全部退场。

结束时调用 `release_kv_cache(req, tree_cache, checkpoint=True)`，把 KV 插进 radix 树；关着 radix cache 时退回普通释放。对 rerank 来说，一次带 $`N`$ 篇文档的 `/v1/rerank` 请求会在 HTTP 层拆成 $`N`$ 条内部 prefill 请求送进调度队列，算完后再聚合成有序列表返回。

### 1.2 接口和压测

embedding 模式暴露 `/v1/embeddings`（OpenAI 兼容）和 `/encode`，分类模型走 `/classify` 和 `/v1/classify`，rerank 走 `/v1/rerank`（`srt/entrypoints/http_server.py` 的 993、1006、1883、1899、2102 行）。`/v1/rerank` 直接返回一个列表，每项是 `{"index", "score"}`（`srt/entrypoints/openai/protocol.py:1729`），和 vLLM 包在 `results` 里的格式不同。

压测用 `sglang.bench_serving --backend sglang-embedding`，它打 `/v1/embeddings`（`benchmark/serving.py:981`、`:999`）。对 embedding 后端，输出里跳过生成 token 数和 TTFT、TPOT、ITL 三组（`:1770` 前的判断），只剩每秒请求数、输入 token 吞吐和端到端延迟分位数。SGLang 没有 rerank 的压测后端，本章用 `pool_client.py` 的 `bench --rerank-docs` 补上。

> 🔁 **回到主线**：embedding 请求在 prefill 之后就结束，调度上没有新东西，生成模型调参里围绕 decode 的那一半旋钮全部失效。真正要操心的是起服时引擎有没有把模型认对，这是下一章的内容。

## 第 2 章 起服：引擎替你决定的和要手写的

![只有编码器结构会被自动认成 embedding，其余要手写](assets/25-embedding-rerank/fig-02.svg)

### 2.1 引擎对生成模型的判定规则

`is_generation_model`（`srt/configs/model_config.py:2378`）先看 `--is-embedding`，再查一份非生成架构的名单：XLMRobertaModel 和 XLMRobertaForSequenceClassification 都在名单上（`:2398`），所以 bge-m3 和 bge-reranker-v2-m3 自动按 embedding 模式起，日志里会打 “Embedding architecture detected: enabling embedding mode automatically.”（`srt/arg_groups/model_hook.py:841`）。Qwen3ForCausalLM 不在名单上，Qwen3-Embedding 不加 `--is-embedding` 就按生成模型起，调 `/v1/embeddings` 时返回 400。SGLang 文档的说法是 “Decoder-style embedding models require `--is-embedding`”（`docs/docs/supported-models/embedding_models.mdx:8`）。

池化方式写在模型实现里：Qwen3 是 `Pooler(pooling_type=PoolingType.LAST, normalize=True)`（`srt/models/qwen3.py:594`），取最后一个 token 并做 L2 归一化；XLM-R 编码器取 CLS。这也解释了为什么因果注意力的 Qwen3-Embedding 能开分块 prefill 与前缀复用，而取 CLS 或均值池化的架构做不到：取最后一个 token 只依赖前缀算出的 KV 状态，不需要回头修改已经算好的位置隐藏态。

### 2.2 四类模型的起法

| 模型 | 结构 | SGLang 起服参数（`python3 -m sglang.launch_server --model-path ...` 之后） |
|-|-|-|
| Qwen3-Embedding-0.6B、4B、8B | Qwen3ForCausalLM，因果注意力，LAST 池化，矩阵乘参数 440M、3633M、6946M | `--is-embedding` |
| bge-m3 | XLMRobertaModel，双向注意力，CLS 池化，302M | `--attention-backend triton --disable-radix-cache --chunked-prefill-size -1` |
| bge-reranker-v2-m3 | XLMRobertaForSequenceClassification，cross-encoder，302M | `--is-embedding --attention-backend triton --disable-radix-cache --chunked-prefill-size -1`（照抄 `rerank_models.mdx`） |
| Qwen3-Reranker-0.6B | Qwen3ForCausalLM，用 yes 和 no 两个 token 的概率打分，440M | `--trust-remote-code --disable-radix-cache --chat-template examples/chat_template/qwen3_reranker.jinja`，不加 `--is-embedding` |

矩阵乘参数按 `config.json` 逐项累加，只算注意力投影和 MLP，不含词表 embedding。bge-reranker-v2-m3 的架构已经在自动识别的名单上，文档命令里的 `--is-embedding` 是冗余的，照抄不会出错。

### 2.3 Qwen3-Reranker 禁加 --is-embedding 的原因

SGLang 没有像 vLLM 那样把 Qwen3-Reranker 改成分类头，而是保留生成模型，靠打分接口取下一个 token 的概率。`/v1/rerank` 收到请求后先认后端：模板里出现 `answer can only be "yes" or "no"` 这类文字，就走 decoder 打分（`srt/entrypoints/openai/serving_rerank.py:57`、`:88`）。decoder 打分路径先检查服务是不是生成模式，不是就直接报错，提示 “Please relaunch without --is-embedding”（`:365`）；然后对每个 (query, 文档) 渲染模板，调用 `score_prompts` 只取 yes 和 no 两个 token 的概率（`:381`），分数是 $`P(\text{yes}) / (P(\text{yes}) + P(\text{no}))`$（`:114`）。

所以 `--chat-template` 也是必需的：没有它，引擎认不出这是 decoder reranker，会退回 cross-encoder 路径，返回 400。代价方面，即使在最后一个位置算整张 `lm_head`，每个句对也只多 $`2 \times 1024 \times 151{,}669 \approx 0.31\text{ GFLOP}`$，100 个句对共 31.1 GFLOP，不到第 5 章总量的 0.06%。

> 🔁 **回到主线**：四类模型里，引擎只自动认出了 bge 系列；Qwen3-Embedding 要加 `--is-embedding`，Qwen3-Reranker 要不加并配模板，两处写反都要到第一条请求才报错。模型认对以后，下一个问题是 radix cache、分块预算和显存池该怎么配，这由注意力方向和流量形态共同决定。

## 第 3 章 缓存、批预算与显存账：只有 Gemma 系会被自动关掉

![只有 Gemma 系会被自动关掉 radix cache 和分块](assets/25-embedding-rerank/fig-03.svg)

### 3.1 RadixAttention 在纯向量化与共享查询精排上的分化

双向注意力的模型不能分块，也不能复用前缀：每个 token 都要看到整条输入，前缀的 KV 同样依赖后面的内容。SGLang 用 `EmbeddingModelSpec` 描述每种 embedding 架构，其中 `safe_disable_radix_cache` 和 `safe_disable_chunked_prefill` 为真的才会在启动时被自动关掉（`srt/arg_groups/model_hook.py:843` 起）。在 `srt/configs/embedding_model_spec.py` 里，只有 EmbeddingGemma 和 EmbeddingGemma2 两个 spec 把这两项设成真；XLM-R、BERT 这些编码器的 spec 没有设。所以 bge 系列的文档命令要手动加 `--disable-radix-cache --chunked-prefill-size -1`，这两项属于正确性约束。不加时会发生什么，本篇没有验证。

即便换到因果注意力配 LAST 池化的模型，RadixAttention 的收益也按业务形态一分为二：

- **纯文档入库与语料向量化（Qwen3-Embedding 离线批量）**：每篇文档标题与正文各异，即便拼上 10 到 30 token 指令也只占 512 到 4096 token 输入的极小比例。此时开着 radix cache，每条请求插树后再按 LRU 逐出，徒增 CPU 维护开销并把显存占在低命中旧 KV 上，显式加 `--disable-radix-cache` 更干净。
- **共享查询精排（Qwen3-Reranker）与长指令模板查询**：一次检索把同一 query 与系统指令复制给 50 到 100 篇文档，共享前缀固定（默认模板加 32 token 查询共 93 token），后续句对可跳过前缀计算。SGLang 文档给 Qwen3-Reranker 的命令附带 `--disable-radix-cache`，把这部分收益默认关掉了，第 5 章给出定量折损。

### 3.2 批预算权衡：无 decode 之后的调度策略

每步新进的 prefill token 受两个预算约束：`max_prefill_tokens` 默认 16384（`srt/arg_groups/fields/schedule.py:81`），以及 `chunked_prefill_size`。两者都在 `PrefillAdder` 里逐个请求扣减，任一用完就停止加请求（`srt/managers/schedule_policy.py:900`、`:953`），此外还受 `--max-running-requests` 的条数上限约束。`chunked_prefill_size` 的默认值按显存分档（`srt/arg_groups/memory_hook.py:89` 起，80 GB 卡落在 `:132` 那一档）：

| 单卡显存 | `chunked_prefill_size` | 典型卡 |
|-|-|-|
| 小于 20 GB | 2048 | T4、4080 |
| 20–60 GB | 4096 | A10、L40S |
| 60–160 GB | 8192 | A100 80 GB、H100、H200 |
| 160 GB 及以上 | 16384 | B200 |

和 vLLM 有一处不同：SGLang 不区分 A100 和 H100，80 GB 的卡都是 8192；vLLM 在 A100 上是 2048。关掉分块（设为 -1）后，每步只剩 `max_prefill_tokens` 一个上限，bge-m3 一步最多能放 16384 个 token，即 32 条 512 token 的输入。

理解池化调度最关键的一点，是生成模型和编码器流量对批预算的诉求完全不同。在生成服务里，拆小 `--chunked-prefill-size` 是为了防止长 prefill 堵住同机 decode 步、保住 TPOT 与 ITL。到了只有 prefill 的 embedding 服务里，decode 消失了，批预算剩下两个硬约束：

1. **单步队头阻塞粒度（混合长短文档尾延迟）**：一个 batch 进入 GPU 前向后，新到的短查询必须等到整步算完才能排进下一轮。按第 4 章 Roofline 口径（H100 SXM，40% MFU），Qwen3-Embedding-0.6B 处理 512 token 输入时，预算 2048（4 条）单步只要 4.86 ms，8192（16 条）是 19.46 ms，16384（32 条）涨到 38.92 ms。三者每秒算力上限完全相同（都已越过 111 token 拐点），但单步阻塞时间差了 8 倍。若池内混进 4096 或 8192 token 长文档，阻塞会进一步放大：0.6B 上 2 篇 8192 文档塞满 16384 预算要算 75.39 ms，bge-m3 上 2 篇 8192 文档要算 58.37 ms；而在 8B 上，默认 8192 预算跑 1 篇 8192 文档单步就要堵死 337.70 ms，紧随其后的 32 token 在线查询即便自身算力不到 1 ms，端到端延迟也会抬到 340 ms 以上。
2. **前向激活显存峰值**：单步拼进来的总 token 数 $`T`$ 直接决定每层 MLP 与注意力临时缓冲区大小。对关分块的双向编码器（`--chunked-prefill-size -1`），`--max-prefill-tokens` 是防止瞬间塞进过多长文档触发 OOM 的唯一闸门，且下限不能低于最大文档长度（如 bge-m3 的 8192），否则单条超长文档排不进队列。

据此，批预算按三类流量配：
- **在线低延迟检索**：因果模型把 `--chunked-prefill-size` 压到 2048 或 4096，算力吞吐几乎不降，却能把长文档队头阻塞切成 5 到 10 ms 的细片。
- **离线全量建库**：保持 8192 到 16384，减少每千条文档对应的 Python 调度和 ZMQ 收发开销。
- **双向编码器（bge-m3、bge-reranker-v2-m3）**：必须 `--chunked-prefill-size -1`，每步总 token 上限直接落到 `--max-prefill-tokens`（建议 8192 到 16384）。

### 3.3 `--is-embedding` 的显存账本与不写 KV 的边界

生成服务的显存大头永远是 KV cache：几百个长对话并发停在 decode 阶段，动辄吃掉 40 到 60 GiB 显存。换成 `--is-embedding` 之后，请求算完一步 prefill 就释放，活跃 KV 只覆盖当前正在计算的那一个步长（以及正在跨步分块的少数长文档），整张卡的显存账彻底改写。下表按 `sim_pool.py` 中的结构参数（BF16 权重、BF16 KV）拆出六个模型的三项真实占用：

| 模型 | 矩阵乘权重 | 词表嵌入权重 | 权重合计 | 每 token KV | 8192 token 活跃 KV | 8192 和 16384 步 MLP 激活峰值 |
|-|-|-|-|-|-|-|
| Qwen3-Embedding-0.6B | 0.88 GB | 0.31 GB | 1.19 GB | 112 KiB | 896 MiB | 96 MiB、192 MiB |
| Qwen3-Embedding-4B | 7.27 GB | 0.78 GB | 8.04 GB | 144 KiB | 1,152 MiB | 304 MiB、608 MiB |
| Qwen3-Embedding-8B | 13.89 GB | 1.24 GB | 15.13 GB | 144 KiB | 1,152 MiB | 384 MiB、768 MiB |
| bge-m3 | 0.60 GB | 0.51 GB | 1.12 GB | 96 KiB | 768 MiB | 64 MiB、128 MiB |
| bge-reranker-v2-m3 | 0.60 GB | 0.51 GB | 1.12 GB | 96 KiB | 768 MiB | 64 MiB、128 MiB |
| Qwen3-Reranker-0.6B | 0.88 GB | 0.31 GB | 1.19 GB | 112 KiB | 896 MiB | 96 MiB、192 MiB |

口径说明：权重合计按矩阵乘权重加词表嵌入表估算（`vocab * hidden * 2` 字节，未计极小的 LayerNorm 缩放项）；每 token KV 按 $`2 \times L_{\text{layer}} \times H_{\text{kv}} \times d_{\text{head}} \times 2`$ 字节算（例如 0.6B 为 $`2 \times 28 \times 8 \times 128 \times 2 = 114{,}688\text{ B} = 112\text{ KiB}`$）；MLP 激活峰值按单层并发存活的中间张量算（SwiGLU 的 gate 与 up 投影同时在显存中，为 $`2 \times T \times d_{\text{inter}} \times 2`$ 字节；XLM-R 两层前馈为 $`T \times d_{\text{inter}} \times 2`$ 字节），不含注意力 QKV 投影缓冲和 PyTorch 内存池碎片。

这张账本直接点破两个常见的显存误区：

- **默认 `--mem-fraction-static` 会把几十 GiB 锁进空转 KV 池**。在 80 GB H100 上跑 Qwen3-Embedding-0.6B，权重加 8192 token 活跃 KV 与激活不足 3 GB，但默认约 0.88 会预先划走约 68 GB 给 paged KV 池。无公共前缀的语料入库命中率接近零，反而堵死同卡部署 embedding 与 rerank 的空间。配合 `--disable-radix-cache` 时，可把 `--mem-fraction-static` 压低到 0.25 到 0.40（保证大于 2 到 4 倍单步活跃 KV），释放显存给激活峰值或共卡实例。
- **`--prefill-only-disable-kv-cache` 省显存，不省时间**。它让 embedding 模式跳过 paged KV 物理分配，注意力直接用当前步 K 和 V 计算（`srt/mem_cache/memory_pool.py:3510` 的 `NoOpMHATokenToKVPool`），但有 6 项前提，缺一项启动即报错（`srt/mem_cache/kv_cache_configurator.py:812`）：`--is-embedding`、`--chunked-prefill-size -1`、`--disable-radix-cache`、FA3 或 FA4 prefill 后端、KV 不能是 FP4、不开 context parallel。参数说明写明 “Scheduler admission accounting is unchanged”，单步条数上限不变；满速下 0.6B 写 KV 约 48 GB/s，仅占 H100 HBM 带宽的 1.4%，因此该开关价值在显存紧张与共卡，不在提速。

> 🔁 **回到主线**：bge 系列的两个开关要手动关，Qwen3-Embedding 按默认开着，80 GB 卡上每步预算 8192 token；无 decode 之后，批预算调的是长短文档的队头阻塞和激活峰值，不写 KV 只省显存。开关和显存账定了，剩下能算的是不同长度和批预算下每一步要花多少时间，这是下一章的算力账本。

## 第 4 章 账本：一步的时间、长文档膨胀和吞吐上限

![同一张 H100，0.6B 每秒 822 条，8B 只有 55 条](assets/25-embedding-rerank/fig-04.svg)

### 4.1 512 token 基准线：一步即入算力区

账本的算法和引擎无关，和 VLLM-26 第 4 章是同一套数：前向一次，每个 token 的 FLOP 由矩阵乘和注意力两部分组成：

$$
\text{FLOP/token}(L) = 2 \cdot P_{\text{matmul}} + 4 \cdot L_{\text{layer}} \cdot H_q \cdot d_{\text{head}} \cdot L_{\text{seen}}
$$

其中因果注意力平均可见 $`L_{\text{seen}} = (L + 1) / 2`$，双向注意力每个 token 都能看到整句，$`L_{\text{seen}} = L`$。输入 512 token 时：

| 模型 | GFLOP / token | 每步读权重 | 算力拐点（token） | 上限（条/秒） | 8192 token 一步 |
|-|-|-|-|-|-|
| Qwen3-Embedding-0.6B | 0.94 | 0.88 GB，0.26 ms | 111 | 822 | 19.46 ms |
| Qwen3-Embedding-4B | 7.42 | 7.27 GB，2.17 ms | 116 | 104 | 153.61 ms |
| Qwen3-Embedding-8B | 14.04 | 13.89 GB，4.15 ms | 117 | 55 | 290.80 ms |
| bge-m3 | 0.65 | 0.60 GB，0.18 ms | 109 | 1,181 | 13.55 ms |

口径：H100 SXM，BF16 稠密峰值 989 TFLOPS，HBM 3.35 TB/s；MFU 按 40% 假设；8192 token 即 16 条 512 token 的输入。上限只算算力，不含排队、tokenize 和网络。`sim_pool.py` 的 `ledger` 场景按 vLLM 的预算排批，没有移植 SGLang 的 `PrefillAdder`；在 H100 上两家的预算都是 8192，结果一致。

以 Qwen3-Embedding-0.6B 为例：读一遍 0.88 GB 权重要 0.26 ms，这段时间在 40% MFU 下能算 111 个 token 的前向。一步超过 111 个 token 就进入算力区，而一条 embedding 输入就有几百个 token，所以几乎每一步都受算力限制。bge-m3 的每 token 运算量比 Qwen3-Embedding-0.6B 少三成，上限高出 44%；8B 的上限只有 0.6B 的 1/15，换模型前先确认召回指标的提升值这个价。

### 4.2 长度膨胀与批预算敏感度

把文档长度从 512 token 拉长到 4096 和 8192 token，注意力的二次项开始抬头，且双向注意力的膨胀速度是因果注意力的两倍。下表全部由 `sim_pool.py` 在同一 H100 SXM、40% MFU 口径下算出，展示文档长度与每步批预算如何共同决定单步耗时：

| 模型 | 单条长度 | GFLOP / token | 吞吐上限（条/秒） | 预算 2048 单步 | 预算 4096 单步 | 预算 8192 单步 | 预算 16384 单步 |
|-|-|-|-|-|-|-|-|
| Qwen3-Embedding-0.6B | 512 | 0.94 | 822 | 4.86 ms（4 条） | 9.73 ms（8 条） | 19.46 ms（16 条） | 38.92 ms（32 条） |
| Qwen3-Embedding-0.6B | 4096 | 1.35 | 72 | 需分块 | 13.98 ms（1 条） | 27.97 ms（2 条） | 55.94 ms（4 条） |
| Qwen3-Embedding-0.6B | 8192 | 1.82 | 27 | 需分块 | 需分块 | 37.70 ms（1 条） | 75.39 ms（2 条） |
| Qwen3-Embedding-4B | 512 | 7.42 | 104 | 38.40 ms（4 条） | 76.80 ms（8 条） | 153.61 ms（16 条） | 307.22 ms（32 条） |
| Qwen3-Embedding-8B | 512 | 14.04 | 55 | 72.70 ms（4 条） | 145.40 ms（8 条） | 290.80 ms（16 条） | 581.59 ms（32 条） |
| Qwen3-Embedding-8B | 8192 | 16.31 | 3 | 需分块 | 需分块 | 337.70 ms（1 条） | 675.39 ms（2 条） |
| bge-m3 | 512 | 0.65 | 1,181 | 3.39 ms（4 条） | 6.77 ms（8 条） | 13.55 ms（16 条） | 27.10 ms（32 条） |
| bge-m3 | 4096 | 1.01 | 96 | 排不进 | 10.42 ms（1 条） | 20.85 ms（2 条） | 41.69 ms（4 条） |
| bge-m3 | 8192 | 1.41 | 34 | 排不进 | 排不进 | 29.18 ms（1 条） | 58.37 ms（2 条） |

表里藏着三个直接指导线上容量规划的事实：

1. **长文档的双重惩罚**：Qwen3-Embedding-0.6B 的输入从 512 拉到 4096，长度只乘了 8，但每 token FLOP 因为注意力项从 0.06 G 涨到 0.47 G 而上升了 44%（0.94 G 变成 1.35 G），结果单卡吞吐从 822 条/秒掉到 72 条/秒，跌了 11.4 倍。bge-m3 的双向注意力在 8192 token 时每 token FLOP 涨到 1.41 G，比 512 token 时高出 117%，此时 bge-m3 相对 Qwen3-Embedding-0.6B 的算力优势从 44% 缩窄到 26%。
2. **批预算和端到端延迟线性挂钩**：当输入处于 512 token 且单步超过 111 token 时，把预算从 8192 调到 2048，四款模型的单步耗时全部精准缩小为四分之一。排在第 $`k`$ 步的请求延迟约等于 $`k`$ 倍单步耗时加排队时间；对于要求 p99 压在 50 ms 以内的在线向量化服务，用 4B 或 8B 模型时，预算设 8192 连一步都超标（153.61 ms 和 290.80 ms），必须下调 `--chunked-prefill-size` 或换 0.6B。
3. **双向编码器预算不能小于最大文档长度**：bge-m3 关掉分块后，预算低于单条长度就排不进队列；因此服务 8192 长文档的 bge-m3 实例，`--max-prefill-tokens` 下限必须卡在 8192，不能靠调小预算来切分长文。

> 🔁 **回到主线**：embedding 请求的成本几乎全是 prefill 的算力，可以按 token 数和长度二次项精准算清，两家引擎在这一层没有差别。按这个账去看一个检索系统，钱花在哪一步，就看每次查询在线要过模型多少个 token，这是下一章召回和精排的分工问题。

## 第 5 章 召回与精排：SGLang 默认拿不到共享前缀

![精排 100 篇的在线算力是召回的 1274 倍](assets/25-embedding-rerank/fig-05.svg)

### 5.1 一次查询的账

设一次查询的 query 有 32 个 token，候选文档 100 篇，每篇 512 token：

| 做法 | 在线 token | GFLOP | 算力下限 |
|-|-|-|-|
| bi-encoder（Qwen3-Embedding-0.6B），只算 query | 32 | 28.3 | 0.072 ms |
| cross-encoder（bge-reranker-v2-m3） | 54,800 | 36,050 | 91.128 ms |
| Qwen3-Reranker-0.6B，按文档命令（关 radix cache） | 61,800 | 58,821 | 148.688 ms |
| Qwen3-Reranker-0.6B，开 radix cache 且前缀全部命中 | 53,880 | 51,283 | 129.633 ms |

bi-encoder 的文档向量在入库时离线算好，查询时只算 query 的向量再做 100 次点积。cross-encoder 要把每个 (query, 文档) 对整段过一遍模型，XLM-R 的句对每对 $`32 + 512 + 4 = 548`$ 个 token，100 对是 54,800 个，和召回差 1274 倍。所以检索系统先用向量召回几百篇，再只对前几十篇精排。

### 5.2 共享前缀复用、首步冷启与页对齐账本

Qwen3-Reranker 的模板在 query 之前有 61 个 token，query 和文档之间 4 个，文档之后 9 个（用 Qwen3 tokenizer 对默认 instruction 数出来的）。单个句对总长为 $`L = 61 + q + 4 + d + 9`$。同一次查询的 $`N`$ 个句对共享前 $`P = 61 + q`$ 个 token；当 $`q = 32`$ 时，$`P = 93`$。

如果按页大小 $`B_{\text{page}}`$ 对齐，能复用的前缀长度为 $`H = \lfloor P / B_{\text{page}} \rfloor \times B_{\text{page}}`$。按 16 token 一页算，$`H = 80`$，100 对理想情况下共省 $`99 \times 80 = 7{,}920`$ 个 token，算力下限从 148.688 ms 降到 129.633 ms（降幅 12.8%）。但真实调度里有两项关键折损和一项额外空间，往往被静态估算忽略：

1. **首步同批冷启折损**：当客户端一次发来带 $`N`$ 篇文档的 `/v1/rerank` 请求，这 $`N`$ 个句对同时涌进等待队列。调度器按单步预算（例如 8192 token）拼第一批，会一次装进 $`k_1 = \min(N, \lfloor 8192 / L \rfloor)`$ 个句对。在第一步执行完成、KV 写回 radix 树之前，这 $`k_1`$ 个句对互相看不到对方的共享前缀，全部按冷启算；只有排在第二步及以后的 $`N - k_1`$ 个句对能命中前缀。当 $`N`$ 较小且文档较短时（例如 $`N = 20`$、$`d = 256`$、$`L = 362`$），20 个句对合计只有 7,240 token，全部塞进第一步，首步冷启直接让前缀复用率归零。
2. **页对齐粒度差异**：`test_sim_pool.py` 里的 `test_prefix_needs_full_block` 专门钉住了分页截断效应。在 16 token 一页的约束下，93 个共享 token 尾巴上多出的 13 个 token 无法复用；而 SGLang 默认的基数树 `--page-size 1` 可以在逐 token 粒度上复用全部 93 个前缀 token（开启 FA3 等分页后端时页大小会切到 16 或 64，复用率相应回落）。

把这两种效应与候选数 $`N`$、文档长度 $`d`$ 交叉展开（`sim_pool.py` 同口径，H100 SXM、40% MFU、$`q = 32`$、单步预算 8192）：

| 候选数与文档长 | bge-reranker-v2-m3 | Qwen3 无前缀 | Qwen3 页 16 上限 | Qwen3 页 16 含首步冷启 | Qwen3 页 1 上限 |
|-|-|-|-|-|-|
| 20 篇、256 token | 9.34 ms | 16.88 ms | 13.34 ms（省 21.0%） | 16.88 ms（$`k_1 = 20`$，省 0.0%） | 12.76 ms（省 24.4%） |
| 50 篇、256 token | 23.35 ms | 42.20 ms | 33.06 ms（省 21.7%） | 36.98 ms（$`k_1 = 22`$，省 12.4%） | 31.58 ms（省 25.2%） |
| 100 篇、256 token | 46.70 ms | 84.41 ms | 65.94 ms（省 21.9%） | 69.86 ms（$`k_1 = 22`$，省 17.2%） | 62.94 ms（省 25.4%） |
| 20 篇、512 token | 18.23 ms | 29.74 ms | 26.08 ms（省 12.3%） | 28.39 ms（$`k_1 = 13`$，省 4.5%） | 25.49 ms（省 14.3%） |
| 50 篇、512 token | 45.56 ms | 74.34 ms | 64.91 ms（省 12.7%） | 67.22 ms（$`k_1 = 13`$，省 9.6%） | 63.38 ms（省 14.7%） |
| 100 篇、512 token | 91.13 ms | 148.69 ms | 129.63 ms（省 12.8%） | 131.94 ms（$`k_1 = 13`$，省 11.3%） | 126.54 ms（省 14.9%） |
| 100 篇、1024 token | 189.76 ms | 288.65 ms | 268.42 ms（省 7.0%） | 269.64 ms（$`k_1 = 7`$，省 6.6%） | 265.13 ms（省 8.1%） |

从表里可以直接看出两条选型分界线：
- **文档越短、候选越多，共享前缀越值钱**。每篇 256 token、候选 100 篇时，页 16 含首步冷启仍能省下 17.2% 算力，页 1 上限可达 25.4%；而文档长到 1024 token 时，93 token 前缀在 1130 token 句对里占比跌破一成，算力节省只剩 6.6% 到 8.1%。
- **即便前缀全部命中，Qwen3-Reranker-0.6B 的算力开销仍高于 bge-reranker-v2-m3**。100 篇 512 token 场景下，前者全命中仍需 129.63 ms，后者只需 91.13 ms（约 1.42 倍差距），原因在于 Qwen3 骨干矩阵乘参数更大（440 M 对 302 M），且每个句对还要多算 74 个模板开销 token。选用 Qwen3-Reranker 看重的是 40k 长上下文能力、多语言和指令可控性，追求纯吞吐和短文本低延迟则 cross-encoder 更占便宜。

SGLang 文档给 Qwen3-Reranker 的命令带 `--disable-radix-cache`，这时一个 token 都不复用，表里「Qwen3 无前缀」就是默认情况。想拿回前缀收益，要去掉这个开关，并自己验证两件事：打分和关着时一致；命中率接近预期。命中率可以开 `--enable-metrics` 后看 `sglang:cache_hit_rate`（`srt/observability/metrics_collector.py:389`）。

> 🔁 **回到主线**：在线算力的大头在精排；SGLang 上 Qwen3-Reranker 的共享前缀默认被关掉，真实命中率受首步冷启和页大小制约，要不要打开看文档长度与候选数。召回的在线成本可以忽略，它的成本挪到了离线：每篇文档的向量存多少维，直接决定向量库的大小，这是下一章的截维问题。

## 第 6 章 截维：dimensions 要先在 config 里声明

![1000 万个向量截到 256 维，存储从 41 GB 降到 10.2 GB](assets/25-embedding-rerank/fig-06.svg)

### 6.1 存储账

1000 万个 FP32 向量的原始存储：Qwen3-Embedding-8B 输出 4096 维，163.8 GB；0.6B 和 bge-m3 输出 1024 维，41.0 GB；截到 512 维是 20.5 GB，256 维 10.2 GB，128 维 5.1 GB；换成 FP16 存储再减半（256 维仅 5.1 GB）。这还没算 HNSW 之类的索引结构。截维的前提是模型训练时用过 Matryoshka 表示学习（MRL），前几维已经携带主要信息；没训练过的模型截维后召回会明显变差。

### 6.2 SGLang 对 dimensions 的校验、裁剪与归一化顺序

请求带 `dimensions` 时，`tokenizer_manager` 依次检查（`srt/managers/tokenizer_manager.py:1485`）：模型是否声明支持 Matryoshka，没有就拒绝，错误信息是 “does not support matryoshka representation, changing output dimensions will lead to poor results”；取值是否大于 0；config 里有 `matryoshka_dimensions` 时是否在列表里；是否超过 `hidden_size`。是否声明看 config 里的 `matryoshka_dimensions` 或 `is_matryoshka`（`srt/configs/model_config.py:919`）。通过之后，池化结果先截取前 `dimensions` 维，再做 L2 归一化（`srt/layers/pooler.py:258`），截出来的向量仍是单位长度，可以直接用点积等价余弦相似度。

这里藏着一个线上常见事故：如果服务端没有放行 `dimensions`，调用方图省事拿到 1024 维归一化向量后在客户端自己切片取前 256 维，却忘了重新做 L2 归一化，那么各条文档截断后的向量模长不再相等（有的剩 0.45，有的剩 0.62）。一旦向量库使用内积（IP）索引做近邻检索，模长偏大的文档会被系统性高估，导致召回排序静默偏移。交由 SGLang 通过 `dimensions` 参数在服务端「先截维、再归一化」，并用 `pool_client.py embed --dimensions 256` 核对输出里的 L2 范数严格等于 1.0000，就能从源头堵住这类偏移。

Qwen3-Embedding 的模型卡说支持自定义输出维度，但 `config.json` 里这两个字段都没有，SGLang 也没有为它单独补。所以要在起服时加 `--json-model-override-args '{"is_matryoshka": true}'`，或者用 `matryoshka_dimensions` 限定允许的几档。这一点两家一致：vLLM 用 `--hf-overrides` 补同一个字段。声明只是告诉引擎「可以截」，引擎不会验证模型是否真的训练过 MRL，上线前要用自己的评测集比较截维前后的召回。

> 🔁 **回到主线**：截到 256 维能把离线存储降到四分之一，但 SGLang 要先在 config 里声明 Matryoshka 才放行，并由服务端先截维再做 L2 归一化。到这里，SGLang 侧的起服、开关、显存、算力和截维都有了结论。vLLM 服务同样的模型时取舍不同，下一章逐项对照，避免把一家的参数照抄到另一家。

## 第 7 章 对照 vLLM：同一个模型，两套起法

| 项目 | SGLang（`8fabf5e`） | vLLM（`0d6f92a`） |
|-|-|-|
| Qwen3-Embedding | 必须 `--is-embedding` | `--runner pooling`，也能靠 sentence-transformers 的 `modules.json` 自动识别 |
| bge 系列 | 自动切 embedding 模式；分块和 radix cache 要手动关 | 自动识别；双向模型自动关分块和前缀复用 |
| Qwen3-Reranker | 保留生成模型，取 yes 和 no 的概率；不加 `--is-embedding`，配模板 | 用 `--hf-overrides` 改成 Qwen3ForSequenceClassification，`lm_head` 折成一行 |
| 每步预算（80 GB 卡） | 8192，A100 和 H100 相同 | H100 8192，A100 2048 |
| 省掉 KV | `--prefill-only-disable-kv-cache`，只省显存 | 无对应开关 |
| 截维 | config 要声明 Matryoshka，起服用 `--json-model-override-args` 补；先截维再归一化 | config 要声明 Matryoshka，起服用 `--hf-overrides` 补 |
| rerank 接口 | `/v1/rerank`，返回列表 `[{"index", "score"}]` | `/rerank` 等，返回 `{"results": [{"index", "relevance_score"}]}` |
| 压测 | `sglang.bench_serving --backend sglang-embedding`；没有 rerank 后端 | `vllm bench serve` 有 openai-embeddings 和 vllm-rerank 两个后端 |

两处最容易照抄出错。第一，Qwen3-Embedding 在 SGLang 上要 `--is-embedding`，Qwen3-Reranker 要不加；把 vLLM 的 `--runner pooling` 思路搬过来给 reranker 加上 `--is-embedding`，SGLang 会在第一条 rerank 请求时报错。第二，两家的 rerank 响应格式不同，客户端要兼容两种，`pool_client.py` 的 `parse_rerank` 就是这么做的。

> 🔁 **回到主线**：两家对同一个模型的认法、缓存开关和截维的声明方式都不同，参数不能互相照抄，但第 4–5 章的算力账两家通用。上线后遇到 OOM、尾延迟毛刺或打分异常该查什么、真机上怎么一条条核实，放到最后一章。

## 第 8 章 生产排障与真机验证

### 8.1 生产排障速查表

把线上 embedding 与 rerank 服务最常见的六类故障收拢成下表，按现象反查根因与处置动作：

| 线上现象 | 典型根因 | 定位信号 | 处理动作 |
|-|-|-|-|
| 预填充 OOM 或同卡起第二个实例报显存不足 | 默认 `--mem-fraction-static` 把约 88% 显存锁进空转的 KV 池，留给长文档激活或共卡实例的显存不够 | 启动日志显示 KV 池占几十 GiB；OOM 发生在长文档 burst 或第二个进程加载权重时 | 纯 embedding 调低 `--mem-fraction-static`（如 0.30）；满足 6 项前提时加 `--prefill-only-disable-kv-cache`；限制 `--max-prefill-tokens` |
| 端到端 p50 稳定在 20 ms 内，p99 飙到数百毫秒 | 长短文档混在同一实例，大 `--chunked-prefill-size` 或离线建库突发造成队头阻塞 | 对比请求输入长度分布与延迟分位；监控发现队列等待时间远大于单条算力下限 | 拆开在线短查询与离线批量建库实例；在线因果模型把 `--chunked-prefill-size` 降到 2048 或 4096；双向模型卡紧 `--max-prefill-tokens` |
| 带 `dimensions` 请求直接 400 | 模型 `config.json` 缺少 `is_matryoshka` 或 `matryoshka_dimensions`，被 `tokenizer_manager` 拦截 | 报错含 `does not support matryoshka representation` | 确认模型训练过 MRL 后，起服加 `--json-model-override-args '{"is_matryoshka": true}'` 或指定允许维度列表 |
| 截维后内积检索召回明显下降或排序错乱 | 客户端对已归一化向量直接切片却未重做 L2 归一化，或对未训练 MRL 的模型强行截维 | 用 `pool_client.py embed --dimensions 256` 核对范数；客户端自截后各文档向量模长参差不齐 | 改用服务端 `dimensions` 参数走先截维再归一化；用离线评测集验证该模型在目标维度下的召回损失 |
| 启动即报 `ValueError` 或首条请求返回 400 | `--is-embedding` 漏加（Qwen3-Embedding）或误加（Qwen3-Reranker）；缺少 `--chat-template`；不写 KV 开关缺 6 项前提之一 | 日志出现 `Please relaunch without --is-embedding`，或 `kv_cache_configurator` 指明缺少哪项 flag | 按第 2.2 节与第 3.3 节逐项核对启动参数，启动后用单条探测请求做健康检查，不依赖进程存活判定就绪 |
| 混部检索与生成服务互相拖垮，或切换引擎后 rerank 解析失败 | 生成模型与 `--is-embedding` 不能在同一进程混跑，同卡双进程争抢 SM 算力；客户端按 vLLM 的 `results` 字典解析 SGLang 返回列表 | GPU 利用率长期满载且生成 TPOT 抖动；客户端报 `TypeError` 或 `KeyError: 'results'` | 在线生成与高吞吐向量化物理分卡，必须共卡时用显式 `--mem-fraction-static` 配额加独立端口隔离；客户端用 `parse_rerank` 兼容两种结构 |

### 8.2 CPU 账本与单测复现

先在 CPU 上跑账本和单测，复现第 3 至 6 章的每一组数字（含长文档 4096 token 和短文档 256 token 精排对照）：

```bash
python3 sim_pool.py --scenario models
python3 sim_pool.py --scenario ledger --model qwen3-emb-0.6b --doc-len 512
python3 sim_pool.py --scenario ledger --model qwen3-emb-0.6b --doc-len 4096
python3 sim_pool.py --scenario ledger --model bge-m3 --doc-len 512
python3 sim_pool.py --scenario rerank --docs 100 --query-len 32 --doc-len 512
python3 sim_pool.py --scenario rerank --docs 100 --query-len 32 --doc-len 256
python3 sim_pool.py --scenario mrl --vectors 10000000
python3 test_sim_pool.py
```

16 个单测全部通过后，再进真机验证。

### 8.3 真机部署与客户端验证

上 GPU 后，一个终端用 `serve_pool.sh` 起服务，另一个终端跑压测和 `pool_client.py`；`emb_nokv` 是同一个模型加上不写 KV 的起法，压两遍对比；`rr_qwen` 要把 SGLang 源码克隆到 `$SGLANG_SRC`，用里面的模板。以下命令没有在 GPU 上实跑过：

```bash
bash serve_pool.sh emb
bash serve_pool.sh client
bash serve_pool.sh bench_emb 512
bash serve_pool.sh emb_nokv
bash serve_pool.sh bench_emb 512
bash serve_pool.sh rr_bge
bash serve_pool.sh bench_rr 100
bash serve_pool.sh rr_qwen
bash serve_pool.sh bench_rr 100
```

如果想脱离包装脚本，单独核对截维后的 L2 范数、bi-encoder 召回与 cross-encoder 精排的排序差异，或者自定义并发与文档长度压测，可以直接调用 `pool_client.py`：

```bash
python3 pool_client.py embed  --url http://localhost:30000 --model Qwen/Qwen3-Embedding-0.6B --text "显存不够怎么办" --dimensions 256
python3 pool_client.py search --url http://localhost:30000 --model Qwen/Qwen3-Embedding-0.6B --query "显存不够怎么办" --docs data/docs.txt
python3 pool_client.py rerank --url http://localhost:30000 --model BAAI/bge-reranker-v2-m3 --query "显存不够怎么办" --docs data/docs.txt --engine sglang
python3 pool_client.py bench  --url http://localhost:30000 --model Qwen/Qwen3-Embedding-0.6B --n 400 --concurrency 32 --words 300
python3 pool_client.py bench  --url http://localhost:30000 --model BAAI/bge-reranker-v2-m3 --rerank-docs 100 --n 200 --concurrency 8 --words 200 --engine sglang
```

真机上要核对的五件事：

1. `bench_emb` 在 `--request-rate inf` 下的吞吐，和第 4 章的 822 条/秒相比，反推实际 MFU。
2. `emb` 和 `emb_nokv` 两次压测的吞吐差，验证第 3 章「不写 KV 不省时间」的判断；同时看启动日志里 KV 池占用的显存差。
3. Qwen3-Embedding 不加 `--is-embedding` 起服，调 `/v1/embeddings` 是否返回 400；Qwen3-Reranker 加上 `--is-embedding`，调 `/v1/rerank` 是否报 “not in generation mode”。
4. 去掉 `emb` 里的 `--json-model-override-args`，带 `dimensions` 的请求是否被拒绝；加回后用 `pool_client.py embed --dimensions 256` 确认返回的 L2 范数为 1.0000。
5. 去掉 `rr_qwen` 的 `--disable-radix-cache`、加 `--enable-metrics` 再压一遍，看 `sglang:cache_hit_rate` 是否落在第 5.2 节含首步冷启的区间内，并核对打分与关着时一致。

> 🔁 **回到主线**：真机数字回来以后，先用吞吐反推 MFU，替换第 4 章的 40% 假设；再用两组对照实验确认两个判断：不写 KV 只省显存，打开 radix cache 能拿回 Qwen3-Reranker 视长度而定的前缀算力。起服参数一次定死，批预算按在线和离线拆开，召回和精排的分工持续省算力，实测只是把这几笔账的系数换成真值。

> 📌 **核对清单**
> - 压测只看端到端延迟和每秒条数，`bench_serving` 对 embedding 后端不报 TTFT 和 TPOT。
> - Qwen3-Embedding 加 `--is-embedding`；Qwen3-Reranker 不加，并配 `--chat-template`。
> - bge 系列手动加 `--disable-radix-cache --chunked-prefill-size -1`，引擎不会替你关。
> - 知道 80 GB 卡上每步预算是 8192 token，关掉分块后上限是 `max_prefill_tokens` 16384；在线短查询与离线长文档建库按不同实例和批预算隔离。
> - 纯 embedding 场景按活跃 KV 下调 `--mem-fraction-static`；`--prefill-only-disable-kv-cache` 用在显存紧张或共卡时，不指望它提速。
> - 精排只对召回的前几十篇做；想拿 Qwen3-Reranker 的前缀收益，先验证打分不变并核对首步冷启后的实际命中率。
> - 截维前用自己的评测集确认模型训练过 MRL，再用 `--json-model-override-args` 声明 `is_matryoshka`，由服务端先截维再做 L2 归一化。

## 诚实清单

1. 第 4–5 章的吞吐和延迟全部是 Roofline 估算，MFU 40% 是假设值，没有在 GPU 上实测。验证方法见第 8 章第 1 条。
2. bge 系列不手动关 radix cache 和分块时会发生什么，本篇没有验证，只照文档命令关掉。
3. 「不写 KV 只省显存」是按参数说明和 KV 写入带宽估算的结论，吞吐差没有实测；第 3.3 节的 MLP 激活峰值只计单层同时存活的中间张量，不含注意力临时缓冲与框架显存碎片。
4. Qwen3-Reranker 去掉 `--disable-radix-cache` 后打分是否不变、首步冷启与真实命中率能到多少，没有实测；第 5.2 节表内数字均为按 `sim_pool.py` 与批预算推导的理论值。
5. `serve_pool.sh` 的命令按 `8fabf5e` 的源码和文档写成，没有在 GPU 上跑过；SGLang 版本变化后参数名可能变。
6. Qwen3-Reranker 在最后一个位置是否真的算整张 `lm_head` 没有逐行核实；0.31 GFLOP 每对是按整张算的上限。
7. 模型结构取自 Hugging Face main 分支的 `config.json`，2026 年 11 月 19 日读取。

## 参考文献

源码以 sgl-project/sglang 主干提交 `8fabf5e` 为准，vLLM 对照以 vllm-project/vllm 主干 `0d6f92a` 为准。

[1] sgl-project. srt/managers/scheduler_components/batch_result_processor.py. GitHub (8fabf5e) [https://github.com/sgl-project/sglang/blob/8fabf5e/python/sglang/srt/managers/scheduler_components/batch_result_processor.py](https://github.com/sgl-project/sglang/blob/8fabf5e/python/sglang/srt/managers/scheduler_components/batch_result_processor.py)

[2] sgl-project. srt/configs/model_config.py. GitHub (8fabf5e) [https://github.com/sgl-project/sglang/blob/8fabf5e/python/sglang/srt/configs/model_config.py](https://github.com/sgl-project/sglang/blob/8fabf5e/python/sglang/srt/configs/model_config.py)

[3] sgl-project. srt/configs/embedding_model_spec.py. GitHub (8fabf5e) [https://github.com/sgl-project/sglang/blob/8fabf5e/python/sglang/srt/configs/embedding_model_spec.py](https://github.com/sgl-project/sglang/blob/8fabf5e/python/sglang/srt/configs/embedding_model_spec.py)

[4] sgl-project. srt/arg_groups/memory_hook.py. GitHub (8fabf5e) [https://github.com/sgl-project/sglang/blob/8fabf5e/python/sglang/srt/arg_groups/memory_hook.py](https://github.com/sgl-project/sglang/blob/8fabf5e/python/sglang/srt/arg_groups/memory_hook.py)

[5] sgl-project. srt/mem_cache/kv_cache_configurator.py. GitHub (8fabf5e) [https://github.com/sgl-project/sglang/blob/8fabf5e/python/sglang/srt/mem_cache/kv_cache_configurator.py](https://github.com/sgl-project/sglang/blob/8fabf5e/python/sglang/srt/mem_cache/kv_cache_configurator.py)

[6] sgl-project. srt/entrypoints/openai/serving_rerank.py. GitHub (8fabf5e) [https://github.com/sgl-project/sglang/blob/8fabf5e/python/sglang/srt/entrypoints/openai/serving_rerank.py](https://github.com/sgl-project/sglang/blob/8fabf5e/python/sglang/srt/entrypoints/openai/serving_rerank.py)

[7] SGLang Docs. Embedding Models (8fabf5e) [https://github.com/sgl-project/sglang/blob/8fabf5e/docs/docs/supported-models/embedding_models.mdx](https://github.com/sgl-project/sglang/blob/8fabf5e/docs/docs/supported-models/embedding_models.mdx)

[8] SGLang Docs. Rerank Models (8fabf5e) [https://github.com/sgl-project/sglang/blob/8fabf5e/docs/docs/supported-models/rerank_models.mdx](https://github.com/sgl-project/sglang/blob/8fabf5e/docs/docs/supported-models/rerank_models.mdx)

[9] Qwen. Qwen3-Embedding-0.6B. Hugging Face [https://huggingface.co/Qwen/Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B)

[10] Qwen. Qwen3-Reranker-0.6B. Hugging Face [https://huggingface.co/Qwen/Qwen3-Reranker-0.6B](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B)

[11] BAAI. bge-m3. Hugging Face [https://huggingface.co/BAAI/bge-m3](https://huggingface.co/BAAI/bge-m3)

[12] BAAI. bge-reranker-v2-m3. Hugging Face [https://huggingface.co/BAAI/bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3)

[13] Kusupati A, et al. Matryoshka Representation Learning. NeurIPS (2022) [https://arxiv.org/abs/2205.13147](https://arxiv.org/abs/2205.13147)

[14] sgl-project. srt/managers/tokenizer_manager.py. GitHub (8fabf5e) [https://github.com/sgl-project/sglang/blob/8fabf5e/python/sglang/srt/managers/tokenizer_manager.py](https://github.com/sgl-project/sglang/blob/8fabf5e/python/sglang/srt/managers/tokenizer_manager.py)

[15] vllm-project. vllm/pooling_params.py. GitHub (0d6f92a) [https://github.com/vllm-project/vllm/blob/0d6f92a/vllm/pooling_params.py](https://github.com/vllm-project/vllm/blob/0d6f92a/vllm/pooling_params.py)

---

[在 Colab 里跑本章 CPU 练习](https://colab.research.google.com/github/zyaochen/zero-to-sglang/blob/main/colab/25-embedding-rerank.ipynb) · 上一章：[SGL-24｜实战｜Qwen3.8-27B：混合 GDN 视觉模型的 SGLang 部署](./24-qwen38-27b-deploy.md) · [目录](./README.md) · 下一章：[SGL-26｜实战｜Qwen4-35B-A3B：源码热路径、三级权重外移与 DFlash2 投机部署](./26-qwen4-35b-a3b-deploy.md)
