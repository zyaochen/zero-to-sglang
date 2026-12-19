#!/usr/bin/env python3
"""Check Markdown prose across the LLM series against the writing style guide.

  python3 tools/check_style.py --all            # check book/*.md and root README.md
  python3 tools/check_style.py --all --stats    # print per-rule error summary
  python3 tools/check_style.py book/01-foo.md   # check specific files

Zero external dependencies (Python 3.11+ stdlib). Exit 1 on any ERROR.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

FENCE = re.compile(r"^\s*(`{3,}|~{3,})")
PRE_OPEN = re.compile(r"<pre\b[^>]*>", re.IGNORECASE)
PRE_CLOSE = re.compile(r"</pre>", re.IGNORECASE)
INLINE_MATH = re.compile(r"\$`[^`\n]+`\$")
CODE_SPAN = re.compile(r"(`+)(.+?)\1")
IMAGE_TAG = re.compile(r"!\[[^\]]*\]\([^)\n]+\)")
MD_LINK = re.compile(r"(?<!!)\[([^\]]*)\]\(([^)\n]+)\)")
RAW_B_TAG = re.compile(r"</?b\b[^>]*>", re.IGNORECASE)
DOUBLE_STAR = re.compile(r"(?<!\*)\*\*(?!\*)")
HEADING_RE = re.compile(r"^(#{1,4})\s+(.+?)\s*$")

PUNCT_CLOSE = set("。，、；：！？）】》」』”’.,;:!?)]\"'")
PUNCT_OPEN = set("（【《「『“‘([\"'")
WORD_OR_CJK = re.compile(r"[一-鿿A-Za-z0-9]")

# S02: Internal / employer / dual-version leaks (avoid flagging bare '字节' = byte
# or public paper affiliations like '字节跳动' / generic LAN term '内网').
INTERNAL_LEAK_PATTERNS = [
    (re.compile(r"@@/?W@@"), "leaked dual-version marker"),
    (re.compile(r"字节内部|字节侧|字节实际|字节的\s*PTU|字节成本基建|基于字节治理"), "employer-specific phrasing"),
    (re.compile(r"公司内部|我们公司|我司"), "internal company phrasing"),
    (re.compile(r"bytedance\.net|byted\.org|larkoffice\.com|feishu\.cn"), "internal URL/domain"),
    (re.compile(r"refs\.json|spec/facts/|h1\s*≤\s*22\s*汉字"), "internal build artifact note"),
    (
        re.compile(r"(?<![A-Za-z0-9._~:/-])(?:/Users/[^/\s\"'`<>]+|/home/[A-Za-z0-9._-]+)"),
        "local home path",
    ),
]

# S03: Document revision log / edit process sections (not operational SRE change logs).
REVLOG_HEADING = re.compile(
    r"^#{1,4}\s+.*(?:修订记录|诚实清单与修订记录|版本记录|更新记录|改稿记录)"
)
REVLOG_CHATTER = re.compile(
    r"按全系列试点规范修订|事实账（\d+\s*条记录|s00\s*核心命题含"
)

# S04: Jargon, buzzwords, and self-coined slang.
UNCONDITIONAL_JARGON = re.compile(
    r"契约|夹具|兜底|护栏|体感|证据窗|抓手|赋能|拉齐|三件套|四件套|开刀"
    r"|喂满|打满|拉爆|顶穿|瘦身|失忆症|硬扛|又慢又肿|短地图|水测试"
)
CLOSED_LOOP_RE = re.compile(r"闭环")
CLOSED_LOOP_OK = re.compile(
    r"开环.{0,6}闭环|闭环.{0,6}开环|闭环(?:压测|负载|控制|扫描|结果|曲线|测试|表|报告|定义|基准|模式|系统|仿真|延迟|吞吐|请求|发压)"
)
GATE_RE = re.compile(r"门禁")
GATE_OK = re.compile(r"(?:CI|发布|灰度|上线|合并|构建|自动)\s*门禁|门禁(?:脚本|检查|流水线)")
LANDING_RE = re.compile(r"落地")
LANDING_OK = re.compile(
    r"(?:不|未|免|无须|无需|避免|减少|绕过|省去|零|禁止|拒绝|防止)\s*落地"
    r"|(?:HBM|SRAM|显存|主存|全局内存|中间矩阵|中间结果|分数矩阵|注意力矩阵|物化).{0,10}落地"
    r"|落地(?:到|至|回)\s*(?:HBM|SRAM|显存|主存|全局内存|磁盘|NVMe|SSD)"
)

# S05: Defensive / contrarian phrasing.
DEFENSIVE_PATTERNS = [
    re.compile(r"并非"),
    re.compile(r"不代表"),
    re.compile(r"不能证明"),
    re.compile(r"不足以说明"),
    re.compile(r"不一定"),
    re.compile(r"不排除"),
    re.compile(r"不是[^。；！？\n]{1,40}而是"),
    re.compile(r"看似[^。；！？\n]{1,30}实则"),
]

# S06: Token/vocab counts written in 万 instead of k/M.
WAN_TOKEN_RE = re.compile(
    r"\d+(?:\.\d+)?\s*万\s*(?:tokens?|词元|词表|上下文)",
    re.IGNORECASE,
)

# S08: Oral-question headings.
ORAL_HEADING_RE = re.compile(r"[？?]|为什么|怎么|如何|到底|吗\s*$|呢\s*$")

# S09 / S10 / S11: Punctuation chaining.
ARROW_RE = re.compile(r"→")
CJK_SLASH_RE = re.compile(r"([一-鿿])\s*/\s*([一-鿿])")
RATE_UNIT_SLASH = re.compile(
    r"(?:元|美元|美分|分|块|字节|字|词元|字符|样本|请求|条|次|步|层|卡|张|核|瓦|焦耳|度|毫瓦|千瓦|比特|位)"
    r"\s*/\s*"
    r"(?:万|千|百|百万|亿|秒|毫秒|微秒|分|分钟|时|小时|天|日|月|年|词元|字|卡|张|核|步|请求|条|层|样本|张卡|节点|机器|次|组|头|参数)"
)

# Curated transliterated person/place/algorithm names that legitimately use middle dot.
TRANSLIT_SURNAMES = (
    "香农|诺依曼|图灵|高斯|欧拉|贝尔曼|拉格朗日|马尔可夫|贝叶斯|牛顿|帕累托"
    "|阿姆达尔|利特尔|迪杰斯特拉|霍夫曼|弗洛伊德|克鲁斯卡尔|辛顿|本吉奥|莱昆"
    "|卡帕西|苏茨克维|达里奥|兰波特|费希尔|林奇|帕特森|亨尼斯|斯特拉森|科恩"
    "|古德费洛|瓦斯瓦尼|沙泽尔|奥特曼|安德烈|克劳德|艾伦|约翰|冯|大卫|杰夫"
    "|丹|理查德|托马斯|查尔斯|罗伯特|詹姆斯|迈克尔|威廉|约瑟夫|爱德华|阿兰"
    "|彼得|保罗|马克|马丁|斯蒂芬|格雷格|布莱恩|肯|丹尼斯|林纳斯|吉多|布兰登"
    "|弗朗索瓦|扬|约书亚|伊利亚|萨姆|达里奥|亚历克斯|克里斯|肖恩|凯文|尼克"
    "|瑞安|乔治|赫伯特|诺伯特|维纳|柯尔莫哥洛夫|切比雪夫|拉普拉斯|傅里叶"
    "|泰勒|莱布尼茨|笛卡尔|泊松|伯努利|爱因斯坦|玻尔兹曼|吉布斯|亥姆霍兹"
    "|费曼|朗道|香|麦克斯韦|法拉第|欧姆|安培|伏特|瓦特|焦耳|赫兹|开尔文"
    "|摩尔|丹纳德|鲁夫林|古斯塔夫森|布鲁克斯|康威|墨菲|奥卡姆|海森堡|薛定谔"
    "|纳什|冯诺|德|圣|拉|麦|范|奥|苏|科|罗|贝|卡|巴|阿|布|克|斯|特|霍|菲"
)
TRANSLIT_NAME_RE = re.compile(r"(?:[一-鿿]{1,4})·(?:[一-鿿]{1,5})")
KNOWN_TRANSLIT_PARTS = re.compile(rf"(?:{TRANSLIT_SURNAMES})")
MATH_DOT_RE = re.compile(r"[A-Za-z0-9_)\]]\s*·\s*[A-Za-z0-9_(\[]")

# S12: Keep-First / Verified-NonCode classifier for inline backticks.
CLI_PREFIXES = (
    "python", "python3", "pip", "pip3", "uv", "git", "vllm", "sglang",
    "llama-cli", "llama-server", "llama-bench", "llama-quantize", "llama-perplexity",
    "nvidia-smi", "nsys", "ncu", "pytest", "ruff", "mkdocs", "torchrun",
    "curl", "docker", "kubectl", "ib_write_bw", "ib_read_bw", "nccl-tests",
    "all_reduce_perf", "numactl", "taskset", "perf", "strace", "lscpu", "lspci",
    "bash", "sh", "zsh", "make", "cmake", "gcc", "g++", "nvcc", "cargo", "npm", "pnpm",
    "export", "cd", "ls", "cat", "grep", "awk", "sed", "find", "chmod", "mkdir",
    "hf", "huggingface-cli", "ollama", "docker-compose", "helm", "etcdctl",
)
CODE_FILE_EXT = re.compile(
    r"\.(?:py|md|mdx|json|ya?ml|sh|c|cc|cpp|cu|cuh|h|hpp|txt|log|toml|cfg|ini|ipynb|svg|png|jpg|csv|tsv|pt|pth|bin|gguf|safetensors|so|whl|lock|html|css|js|ts|rs|go|sql|xml|proto)\b",
    re.IGNORECASE,
)
TENSOR_SHAPE_RE = re.compile(
    r"^\s*[\(\[]\s*[A-Za-z0-9_,\s\*\+\-/·×]+\s*[\)\]]\s*$"
)
HEX_OR_SHA_RE = re.compile(r"^(?:0x[0-9a-fA-F]+|[0-9a-f]{7,40})$")
PARAM_ASSIGN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.\-]*\s*=\s*.+$")
SPECIAL_TOKEN_RE = re.compile(r"^<[^>\n]+>(?:.*</[^>\s]+>)?$")
CODE_CLASS_SUFFIX_RE = re.compile(
    r"^[A-Z][A-Za-z0-9]*(?:Model|Tokenizer|Embedding|Layer|Config|Block|Manager|Engine|Client|Server|Worker|Cache|Scheduler|Dispatcher|Attention|MTP|Pool|Runner|Executor|Router|Planner|Module|Wrapper|Mixin|Handler|Parser|Loader|Decoder|Encoder|Sampler|Processor|Connector)$"
)
CLI_FLAG_RE = re.compile(r"^--?[A-Za-z][A-Za-z0-9_\-]*")
ENV_OR_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*\.[A-Za-z_][A-Za-z0-9_.\(\)]*$")
FUNC_CALL_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.]*\([^)]*\)$")
CAMEL_OR_SNAKE_CODE_RE = re.compile(
    r"^(?:[A-Za-z_][A-Za-z0-9]*_[A-Za-z0-9_]+|[a-z][a-z0-9]*[A-Z][A-Za-z0-9]*)$"
)
BIG_O_RE = re.compile(r"^O\([^)]+\)$")

# Verified non-code categories (S12 targets).
PURE_NUM_OR_UNIT_RE = re.compile(
    r"^(?:[~≈<>≤≥±+\-–—$¥€]?\s*\d[\d,\.\-_~～–—×xX/:\s]*"
    r"(?:%|ms|us|μs|µs|s|ns|min|h|hr|B|KB|KiB|MB|MiB|GB|GiB|TB|TiB|PB|PiB"
    r"|K|k|M|G|T|P|E|tok|tok/s|tokens|tokens/s|TFLOPS|PFLOPS|GFLOPS|FLOPS|FLOP/B|FLOPs/B"
    r"|GB/s|TB/s|MB/s|GiB/s|bps|Gbps|Tbps|QPS|r/s|req/s|W|kW|MW|GHz|MHz|nm|mm|bit|bits|nats|nits|bpp"
    r"|倍|层|头|词|词元|张|卡|步|次|个|万|亿|条|题|单|天|小时|分钟|秒|年|月|日|项|路|台|机|组|段|块|槽|页)?)$"
)
CLUSTER_SPEC_RE = re.compile(
    r"^\d+\s*[×xX]\s*(?:H100|H200|H800|A100|A800|B100|B200|B300|GB200|GB300|L40S?|RTX\s*\d+|MI300X?|TPU|GPU|NVL\d+)(?:\s+[\w\-]+)*$"
)
MODEL_OR_PRODUCT_RE = re.compile(
    r"^(?:"
    r"Qwen[\d\.\-][\w\.\-\s]*|DeepSeek[\-\s][\w\.\-\s]*|Llama[\-\s\d][\w\.\-\s]*|Kimi[\-\s][\w\.\-\s]*|MiniMax[\-\s][\w\.\-\s]*"
    r"|GPT[\-\s][\w\.\-\s]*|Claude[\-\s][\w\.\-\s]*|Gemini[\-\s][\w\.\-\s]*|Mistral[\-\s][\w\.\-\s]*|Mixtral[\-\s][\w\.\-\s]*"
    r"|Gemma[\-\s][\w\.\-\s]*|Phi-[\w\.\-]+|Yi-[\w\.\-]+|GLM[\-\s][\w\.\-\s]*|InternLM[\-\s][\w\.\-\s]*"
    r"|H100|H200|H800|A100|A800|B100|B200|B300|GB200|GB300|NVL72|NVL144|L40S?|RTX\s*\d+(?:\s*Ti)?|MI300X?|MI325X?"
    r"|PyTorch|NumPy|SciPy|vLLM|SGLang|TensorRT(?:-LLM)?|NCCL|CUDA|Triton|CUTLASS|cuBLAS|cuDNN|cuTile"
    r"|FlashAttention(?:-[1234])?|FlashInfer|PagedAttention|RadixAttention|Mooncake|DistServe|Dynamo"
    r"|XGrammar|Outlines|Pydantic|LangGraph|DeepSpeed|Megatron(?:-LM)?|FSDP|Ray|Kubernetes|K8s|Prometheus|Grafana"
    r"|AdamW?|RMSNorm|LayerNorm|Softmax|SwiGLU|GeGLU|SiLU|GELU|ReLU|ReplaySSM|MATH-500|MMLU|GSM8K|HumanEval|SWE-bench"
    r"|Byte-level BPE|Gated GQA|GDN\s*/\s*KDA"
    r")$"
)
ACRONYM_NONCODE_RE = re.compile(
    r"^(?:"
    r"BF16|FP32|FP16|FP8|FP4|FP6|TF32|INT8|INT4|INT2|UINT8|NVFP4|MXFP4|MXFP8|E4M3|E5M2|E2M1"
    r"|MHA|GQA|MQA|MLA|GDN|KDA|DSA|NSA|MoE|FFN|MLP|KV|HBM|HBM3e?|SRAM|DRAM|DDR5|L1|L2|SM|SMEM|RF"
    r"|TTFT|TPOT|ITL|SLO|SLA|QPS|RPS|Goodput|MFU|MBU|HFU|GPU-Util|SM-Util|TDP|PUE|DVFS"
    r"|RoPE|YaRN|ALiBi|LoRA|QLoRA|DoRA|SFT|DPO|PPO|GRPO|RLHF|RLVR|ORPO|RAG|MCP|MTP|EAGLE|BPE|BPB"
    r"|TP|PP|DP|EP|CP|SP|ZeRO|SHM|MPS|MIG|PCIe|NVLink|NVSwitch|RDMA|RoCE|IB|InfiniBand|CXL|SSD|NVMe|GPUDirect"
    r"|KL|PPL|NLL|CE|MSE|VLM|API|P50|P90|P95|P99|P99\.9"
    r"|P99\s+(?:TTFT|TPOT|ITL)|P95\s+(?:TTFT|TPOT|ITL)|P50\s+(?:TTFT|TPOT|ITL)"
    r"|\d+P\d+D|\d+Ψ|SGL-\d+|VLLM-\d+|LCPP-\d+|GPU-\d+|ZTL-\d+|LLM-\d+"
    r")$"
)
CJK_CHAR_RE = re.compile(r"[一-鿿]")
PLAIN_METRIC_WORDS = frozenset({
    "nats", "bits", "tokens", "token", "prefill", "decode",
})
CODE_PROSE_WHITELIST = frozenset({
    "-100", "0", "1", "true", "false", "null", "none", "nan", "inf",
})


def is_keep_code(span: str) -> bool:
    """Return True if an inline backtick span is genuine code/CLI/path/identifier."""
    s = span.strip()
    if not s:
        return True
    # Keep special tokens (<think>, <|im_end|>, <doc id="3">...</doc>), PyTorch -100 sentinel.
    if SPECIAL_TOKEN_RE.match(s) or s == "-100":
        return True
    # Keep genuine PascalCase code class names (e.g. Qwen4Tokenizer, KVCacheBlock).
    if CODE_CLASS_SUFFIX_RE.match(s):
        return True
    # Keep protocol/wire snippets (SSE data:, HTTP headers, escaped newlines).
    if s.startswith("data:") or "\\n" in s:
        return True
    # Keep CLI flags and commands.
    if CLI_FLAG_RE.match(s):
        return True
    first_word = s.split()[0]
    if first_word in CLI_PREFIXES or first_word.startswith(("./", "../")):
        return True
    # Keep file paths and code extensions.
    if CODE_FILE_EXT.search(s):
        return True
    if (
        "/" in s
        and not re.search(r"[一-鿿]", s)
        and (s.startswith("/") or re.match(r"^[A-Za-z0-9_.\-]+(?:/[A-Za-z0-9_.\-]+)+$", s))
        and not PURE_NUM_OR_UNIT_RE.match(s)
        and not re.fullmatch(
            r"(?:[A-Z0-9]+/[A-Z0-9]+|[A-Za-z]+/s|tok/s|req/s|r/s|FLOPs?/B|KiB/tok|B/tok|B/s)",
            s,
        )
    ):
        return True
    # Keep C++/Rust scope, arrow, function calls, attribute chains, assignments.
    if "::" in s or "->" in s:
        return True
    if FUNC_CALL_RE.match(s) and not BIG_O_RE.match(s):
        return True
    if ENV_OR_IDENT_RE.match(s):
        return True
    if PARAM_ASSIGN_RE.match(s):
        # Exclude pure single-letter math assignments like "T = 1.0", "r = 16", "V = 248,320"
        lhs = s.split("=", 1)[0].strip()
        if len(lhs) >= 2 and not re.fullmatch(r"(?:TP|PP|DP|EP|CP|SP|BS|KV)", lhs):
            return True
    # Keep snake_case, camelCase, ALL_CAPS_WITH_UNDERSCORE identifiers (e.g. d_model, KVCacheBlock, NCCL_P2P_LEVEL).
    if "_" in s and not re.search(r"[一-鿿\s]", s) and not re.fullmatch(r"[\d_]+", s):
        return True
    if CAMEL_OR_SNAKE_CODE_RE.match(s) and not MODEL_OR_PRODUCT_RE.match(s):
        return True
    # Keep PascalCase class names that look like code identifiers (2+ internal capitals, not model/product names).
    if (
        re.fullmatch(r"[A-Z][a-z0-9]+(?:[A-Z][A-Za-z0-9]*)+", s)
        and not MODEL_OR_PRODUCT_RE.match(s)
        and not ACRONYM_NONCODE_RE.match(s)
    ):
        return True
    # Keep tensor shapes like (N, d_in), [B, S, H] when containing commas or code dims.
    if TENSOR_SHAPE_RE.match(s) and ("," in s or "_" in s):
        return True
    # Keep git SHAs / hex constants.
    return bool(HEX_OR_SHA_RE.match(s))


def is_overused_backtick(span: str) -> bool:
    """Return True if an inline backtick span is verified non-code prose/number/model/acronym."""
    s = span.strip()
    if not s or is_keep_code(s):
        return False
    # Explicitly strip pure numbers/units (except keep-first -100 already handled).
    if PURE_NUM_OR_UNIT_RE.match(s):
        return True
    if CLUSTER_SPEC_RE.match(s):
        return True
    if MODEL_OR_PRODUCT_RE.match(s):
        return True
    if ACRONYM_NONCODE_RE.match(s):
        return True
    if s in PLAIN_METRIC_WORDS:
        return True
    # CJK inside inline code is almost never valid code unless it is a CLI/log/JSON/URI template.
    if CJK_CHAR_RE.search(s) and not any(
        ch in s for ch in ("{", "}", "==", "!=", "->", "::", "--", ".py", ".sh", "pid=", ":")
    ):
        return True
    # Currency / cost per unit like "$0.018/单", "$2.40/M"
    if re.match(r"^[$¥€]\d", s):
        return True
    # Number + space + non-code unit/noun like "12.42 nats", "64 KiB/tok", "8×H100 SXM5"
    return bool(
        re.match(
            r"^\d[\d,\.]*\s+(?:nats|bits|tokens?|KiB/tok|B/tok|tok/s|GB/s|TB/s|TFLOPS|PFLOPS|ms|us|µs|s|GB|GiB|MB|MiB|KB|KiB|TB|W|kW|MHz|GHz)\b",
            s,
        )
    )


def mask_prose_blocks(text: str) -> list[str]:
    """Return lines with fenced code, <pre>, and $$...$$ display math blanked out."""
    lines = text.splitlines()
    out: list[str] = []
    fenced: str | None = None
    in_pre = False
    in_display = False

    for line in lines:
        m = FENCE.match(line)
        if fenced:
            if m and m.group(1)[0] == fenced[0] and len(m.group(1)) >= len(fenced):
                fenced = None
            out.append("")
            continue
        if m:
            fenced = m.group(1)
            out.append("")
            continue

        if in_pre:
            if PRE_CLOSE.search(line):
                in_pre = False
            out.append("")
            continue
        if PRE_OPEN.search(line):
            if not PRE_CLOSE.search(line):
                in_pre = True
            out.append("")
            continue

        stripped = line.strip()
        if stripped == "$$":
            in_display = not in_display
            out.append("")
            continue
        if in_display:
            out.append("")
            continue
        if stripped.startswith("$$") and stripped.endswith("$$") and len(stripped) >= 4:
            out.append("")
            continue
        if stripped.startswith("$$"):
            in_display = True
            out.append("")
            continue

        out.append(line)
    return out


def strip_inline_protected(line: str, *, keep_code_text: bool = False) -> str:
    """Mask inline math, image tags, link URLs, cross-ref H1 labels, and optionally code spans."""
    s = INLINE_MATH.sub(" ", line)
    s = IMAGE_TAG.sub(" ", s)

    def _replace_link(m: re.Match[str]) -> str:
        label = m.group(1)
        # Preserve cross-chapter link labels quoting full H1 (contains fullwidth ｜).
        if "｜" in label:
            return " "
        return label

    s = MD_LINK.sub(_replace_link, s)
    if not keep_code_text:
        s = CODE_SPAN.sub(" ", s)
    return s


def is_footer_line(line: str, lineno: int, total_lines: int) -> bool:
    if lineno <= total_lines - 5:
        return False
    return bool(
        re.search(r"\[目录\]\((\./)?README\.md\)", line)
        or "colab.research.google.com" in line
        or re.search(r"上一[篇章]|下一[篇章]", line)
    )


def _check_bold_boundaries(line: str, lineno: int) -> list[tuple[str, int, str]]:
    issues: list[tuple[str, int, str]] = []
    clean = INLINE_MATH.sub("X", line)
    clean = CODE_SPAN.sub("X", clean)
    for m in RAW_B_TAG.finditer(clean):
        issues.append(("S01_RAW_HTML_BOLD", lineno, f"raw HTML tag {m.group(0)!r}"))
    positions = [m.start() for m in DOUBLE_STAR.finditer(clean)]
    for idx in range(0, len(positions) - 1, 2):
        o, c = positions[idx], positions[idx + 1]
        before_c = clean[c - 1] if c > 0 else " "
        after_c = clean[c + 2] if c + 2 < len(clean) else " "
        if before_c in PUNCT_CLOSE and WORD_OR_CJK.match(after_c):
            snippet = clean[o : min(len(clean), c + 6)]
            issues.append(
                ("S01_RAW_HTML_BOLD", lineno, f"CommonMark bold boundary collision near {snippet!r}")
            )
        before_o = clean[o - 1] if o > 0 else " "
        after_o = clean[o + 2] if o + 2 < len(clean) else " "
        if WORD_OR_CJK.match(before_o) and after_o in PUNCT_OPEN:
            snippet = clean[max(0, o - 4) : min(len(clean), c + 4)]
            issues.append(
                ("S01_RAW_HTML_BOLD", lineno, f"CommonMark bold boundary collision near {snippet!r}")
            )
    return issues


def _has_non_translit_dot(text: str) -> bool:
    for m in re.finditer(r"·", text):
        idx = m.start()
        # Check math dot product around the dot.
        window = text[max(0, idx - 2) : min(len(text), idx + 3)]
        if MATH_DOT_RE.search(window):
            continue
        # Check transliterated name around the dot.
        name_win = text[max(0, idx - 4) : min(len(text), idx + 6)]
        nm = TRANSLIT_NAME_RE.search(name_win)
        if nm and KNOWN_TRANSLIT_PARTS.search(nm.group(0)):
            continue
        return True
    return False


def check_text(text: str) -> list[tuple[str, int, str]]:
    """Audit Markdown text and return list of (rule_id, lineno, message)."""
    issues: list[tuple[str, int, str]] = []
    masked_lines = mask_prose_blocks(text)
    total_lines = len(masked_lines)

    for lineno, raw_line in enumerate(masked_lines, 1):
        if lineno == 1 or not raw_line.strip():
            continue
        if is_footer_line(raw_line, lineno, total_lines):
            continue

        # S01: raw <b> and CommonMark bold boundaries.
        issues.extend(_check_bold_boundaries(raw_line, lineno))

        # S12: overused inline code backticks (must inspect raw_line minus inline math & image tags).
        no_math = INLINE_MATH.sub(" ", raw_line)
        no_math = IMAGE_TAG.sub(" ", no_math)
        for m in CODE_SPAN.finditer(no_math):
            span = m.group(2)
            if is_overused_backtick(span):
                issues.append(("S12_OVER_BACKTICK", lineno, f"non-code inline backticks `{span}`"))

        # Remaining rules operate on prose with inline math, images, link URLs, and code spans stripped.
        prose = strip_inline_protected(raw_line)
        if not prose.strip():
            continue

        # S02: internal / employer / dual-version leaks.
        for pat, desc in INTERNAL_LEAK_PATTERNS:
            for m in pat.finditer(prose):
                issues.append(("S02_INTERNAL_LEAK", lineno, f"{desc}: {m.group(0)!r}"))

        # S03: revision logs and build chatter.
        if REVLOG_HEADING.match(prose):
            issues.append(("S03_REVLOG", lineno, f"revision log heading: {prose.strip()!r}"))
        elif REVLOG_CHATTER.search(prose):
            issues.append(("S03_REVLOG", lineno, f"revision/build chatter: {prose.strip()[:60]!r}"))

        # S04: jargon / buzzwords / slang.
        for m in UNCONDITIONAL_JARGON.finditer(prose):
            issues.append(("S04_JARGON", lineno, f"jargon/slang {m.group(0)!r}"))
        if CLOSED_LOOP_RE.search(prose) and not CLOSED_LOOP_OK.search(prose):
            issues.append(("S04_JARGON", lineno, "buzzword '闭环' (non-benchmarking context)"))
        if GATE_RE.search(prose) and not GATE_OK.search(prose):
            issues.append(("S04_JARGON", lineno, "buzzword '门禁' (non-CI/release context)"))
        if LANDING_RE.search(prose) and not LANDING_OK.search(prose):
            issues.append(("S04_JARGON", lineno, "buzzword '落地' (non-HBM materialization context)"))

        # S05: defensive / contrarian phrasing.
        for pat in DEFENSIVE_PATTERNS:
            for m in pat.finditer(prose):
                issues.append(("S05_DEFENSIVE", lineno, f"defensive phrasing {m.group(0)!r}"))

        # S06: 万 token -> k / M.
        for m in WAN_TOKEN_RE.finditer(prose):
            issues.append(("S06_WAN_TOKEN", lineno, f"use k/M instead of 万: {m.group(0)!r}"))

        # Heading-specific rules (S07, S08) on lines 2+.
        hm = HEADING_RE.match(prose)
        if hm:
            htext = hm.group(2)
            if "·" in htext and _has_non_translit_dot(htext):
                issues.append(("S07_HEADING_DOT", lineno, f"middle dot in heading: {htext!r}"))
            if ORAL_HEADING_RE.search(htext):
                issues.append(("S08_HEADING_ORAL", lineno, f"oral/question heading: {htext!r}"))
        else:
            # S11: middle dot in prose outside headings.
            if "·" in prose and _has_non_translit_dot(prose):
                issues.append(("S11_PROSE_DOT", lineno, "middle dot '·' chaining in prose"))

        # S09: arrow chaining in prose/tables/headings.
        if ARROW_RE.search(prose):
            issues.append(("S09_PROSE_ARROW", lineno, "arrow '→' chaining in prose"))

        # S10: CJK / CJK chaining (excluding rate/ratio units).
        for m in CJK_SLASH_RE.finditer(prose):
            ctx = prose[max(0, m.start() - 4) : min(len(prose), m.end() + 4)]
            if RATE_UNIT_SLASH.search(ctx):
                continue
            issues.append(("S10_CJK_SLASH", lineno, f"CJK slash chaining near {ctx.strip()!r}"))

    return issues


def check_file(path: Path) -> list[tuple[str, int, str]]:
    return check_text(path.read_text(encoding="utf-8"))


def collect_all_files(root: Path) -> list[Path]:
    files: list[Path] = []
    readme = root / "README.md"
    if readme.exists():
        files.append(readme)
    book = root / "book"
    if book.is_dir():
        files.extend(sorted(book.glob("*.md")))
    return files


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check Markdown writing style.")
    parser.add_argument("files", nargs="*", help="Markdown files to check")
    parser.add_argument("--all", action="store_true", help="Check root README.md and book/*.md")
    parser.add_argument("--stats", action="store_true", help="Print per-rule error summary only")
    parser.add_argument("--root", type=Path, default=ROOT, help="Repository root for --all")
    args = parser.parse_args(argv)

    if args.all:
        targets = collect_all_files(args.root)
    elif args.files:
        targets = [Path(f) for f in args.files]
    else:
        parser.error("specify --all or one or more Markdown files")

    counts: Counter[str] = Counter()
    total_errors = 0
    for path in targets:
        issues = check_file(path)
        for rule_id, lineno, msg in issues:
            counts[rule_id] += 1
            total_errors += 1
            if not args.stats:
                try:
                    rel = path.resolve().relative_to(args.root.resolve()).as_posix()
                except ValueError:
                    rel = str(path)
                print(f"ERROR {rel}:{lineno} [{rule_id}] {msg}")

    if args.stats:
        print(f"files={len(targets)} total_errors={total_errors}")
        for rule_id, cnt in sorted(counts.items()):
            print(f"  {rule_id:<20} {cnt}")
    elif total_errors == 0:
        print(f"OK: {len(targets)} files passed check_style.py with 0 errors")
    else:
        print(f"FAIL: {total_errors} errors across {len(targets)} files")
    return 1 if total_errors else 0


if __name__ == "__main__":
    sys.exit(main())
