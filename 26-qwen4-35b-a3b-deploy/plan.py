"""SGL-26：Qwen4-35B-A3B 在 SGLang 下的离线部署规划器（纯标准库，不依赖 GPU/torch/sglang）。

数字锚定：
  - Qwen/Qwen4-35B-A3B config.json @ c93e56b887（2026-12-03）
  - HF safetensors header 实测拆解（2026-12-11）：BF16 105.84 GiB / FP8 56.03 GiB / NVFP4 43.64 GiB
  - SGLang 主干 13e05b5400（v1.0.0+）：arg_groups/model_overrides/qwen4_exp.py 与 cookbook Qwen4-35B-A3B.mdx

与 vLLM 账本的关键区别：
  1. 主 KV cache 保持 BF16（20 KiB/tok），仅通过 --qsa-indexer-dtype fp8_e4m3 压缩 Indexer 缓存（320 B/tok），
     合计 20.3125 KiB/tok，且压缩 QSA 强制 --page-size 64。
  2. GDN 循环状态在 cookbook NVIDIA 配方中统一用 --mamba-ssm-dtype bfloat16（单槽 31.55 MiB，FP32 为 61.55 MiB）。
  3. PLE n-gram 表卸载策略：CUDA+BF16 默认自动卸载；FP8/NVFP4 默认留 GPU，按显存显式加
     --ple-offload-embedding（RTX 5090）或 --no-ple-offload-embedding（RTX PRO 6000）。
  4. 投机解码支持内置 MTP（NEXTN 3/1/4，D=4）和外挂块扩散 DFlash2（block 8，D=8）。

用法：
  python3 plan.py --gpu h200 --quant bf16 --strategy mtp
  python3 plan.py --gpu rtx-pro-6000 --quant nvfp4 --strategy dflash2
  python3 plan.py --gpu rtx5090 --quant nvfp4 --strategy mtp
  python3 plan.py --gpu dgx-spark --quant fp8 --strategy mtp
  python3 plan.py --cookbook
"""
import argparse
import sys
from dataclasses import dataclass

GIB = 1 << 30
MIB = 1 << 20
CONTEXT_OVERHEAD_MIB = 900

# Qwen4-35B-A3B config.json @ c93e56b887
LAYERS = 40
GDN_LAYERS = 30
QSA_LAYERS = 10
Q_HEADS, KV_HEADS, HEAD_DIM = 16, 2, 256
INDEXER_KV_HEADS, INDEXER_HEAD_DIM, INDEXER_COMPRESS = 1, 128, 4
GDN_K_HEADS, GDN_V_HEADS, GDN_HEAD_DIM, GDN_CONV_K = 16, 32, 128, 4
GDN_CONV_DIM = 2 * GDN_K_HEADS * GDN_HEAD_DIM + GDN_V_HEADS * GDN_HEAD_DIM  # 8192
PLE_CONV_CHANNELS = 2048 * 4  # hidden_size * hc_count = 8192
PLE_CONV_STATE_LEN = (4 - 1) * 3  # (ple_conv_kernel_size - 1) * ngram_size = 9
MAX_POS = 1_048_576
PAGE_SIZE_QSA = 64

# 2026-12-11 HF safetensors header 实测字节
CKPT = {
    'bf16': {
        'repo': 'Qwen/Qwen4-35B-A3B',
        'total_bytes': 113_646_523_896,
        'gpu_bytes': 72_685_606_112,
        'ple_bytes': 40_960_917_784,
    },
    'fp8': {
        'repo': 'Qwen/Qwen4-35B-A3B-FP8',
        'total_bytes': 60_156_564_986,
        'gpu_bytes': 39_676_105_952,
        'ple_bytes': 20_480_459_034,
    },
    'nvfp4': {
        'repo': 'RadixArk/Qwen4-35B-A3B-NVFP4',
        'total_bytes': 46_861_194_748,
        'gpu_bytes': 26_380_735_712,
        'ple_bytes': 20_480_459_036,
    },
}

DFLASH2_REPO = 'RadixArk/Qwen4-35B-A3B-Dflash2'
DFLASH2_DRAFT_BYTES = 1_200_000_000  # 估算草稿及缓冲占用

SLOTS = {'extra_buffer': 5, 'extra_buffer_lazy': 4, 'no_buffer': 3, 'radix_off': 1}
SPEC_SLOTS = {'none': 0, 'mtp': 4, 'dflash2': 8}


@dataclass(frozen=True)
class GPU:
    name: str
    sm: int
    mib: int
    bw: float
    default_mem_frac: float
    unified: bool = False


GPUS = {
    'b300': GPU('B300 288GB', 100, 274_432, 8.0, 0.85),
    'b200': GPU('B200 180GB', 100, 183_359, 8.0, 0.85),
    'h200': GPU('H200 141GB', 90, 143_771, 4.8, 0.85),
    'rtx-pro-6000': GPU('RTX PRO 6000 96GB', 120, 97_887, 1.792, 0.85),
    'dgx-spark': GPU('DGX Spark GB10 128GB', 121, 131_072, 0.273, 0.65, unified=True),
    'rtx5090': GPU('RTX 5090 32GB', 120, 32_607, 1.792, 0.90),
    'gpu-16g-exp': GPU('16GB GPU (Experimental Paged Experts)', 120, 16_384, 0.90, 0.85),
}

# SGLang Cookbook §2.5 / §2.7 / §2.8 实测记录（全部标明出处）
COOKBOOK_RECORDS = [
    ('PRO 6000 (NVFP4 + NEXTN 3/1/4, PLE on GPU, 8K/1K c=1)', '204.17 tok/s e2e | 400.91 tok/s median decode | accept 3.49 | TTFT 2.096 s | VRAM 46.89 GiB'),
    ('PRO 6000 (NVFP4 + NEXTN 3/1/4, PLE on Host, 8K/1K c=1)', '199.75 tok/s e2e | 381.53 tok/s median decode | accept 3.37 | TTFT 2.094 s | VRAM 27.86 GiB'),
    ('RTX 5090 32G (NVFP4 + NEXTN 3/1/4, PLE on Host, 8K/1K c=1)', '248.74 tok/s e2e | median TPOT 2.25 ms | accept 3.30 | TTFT 1.381 s | VRAM 27.72 GiB'),
    ('PRO 6000 (NVFP4 + DFlash2 Marlin, ShareGPT temp=0.6)', 'c=1: 320.3 tok/s | c=8: 1,167.8 tok/s | c=32: 1,757.2 tok/s'),
    ('16 GB Paged Experts (32/256 专家常驻, PRO 6000 限配测得)', '98–99 tok/s median decode | VRAM 12.25 GiB | 容器内存 60.87 GiB'),
]


def default_ple_offload(quant: str, gpu_key: str) -> bool:
    """复刻 sglang arg_groups/model_overrides/qwen4_exp.py:44-49 及 cookbook 显式建议。"""
    if gpu_key in ('rtx5090', 'gpu-16g-exp'):
        return True
    if gpu_key == 'rtx-pro-6000' and quant == 'nvfp4':
        return False
    return quant == 'bf16'


def state_bytes_per_slot(ssm_dtype: str = 'bfloat16') -> int:
    """30 层 GDN + 1 层 PLE short_conv 单槽状态字节（SGLang 默认 cookbook 用 bfloat16）。"""
    ssm_elem = 4 if ssm_dtype == 'float32' else 2
    ssm = GDN_LAYERS * GDN_V_HEADS * GDN_HEAD_DIM * GDN_HEAD_DIM * ssm_elem
    conv = GDN_LAYERS * (GDN_CONV_K - 1) * GDN_CONV_DIM * 2
    ple_conv = PLE_CONV_CHANNELS * PLE_CONV_STATE_LEN * 2
    return ssm + conv + ple_conv


def kv_bytes_per_token(indexer_dtype: str = 'fp8_e4m3', tp: int = 1) -> int:
    """SGLang 主 KV 保持 BF16（20 KiB/tok），仅 Indexer 可走 fp8_e4m3（320 B/tok）。"""
    heads = max(1, KV_HEADS // tp)
    main_kv = 2 * QSA_LAYERS * heads * HEAD_DIM * 2
    idx_elem = 1 if indexer_dtype == 'fp8_e4m3' else 2
    idx_kv = QSA_LAYERS * INDEXER_KV_HEADS * INDEXER_HEAD_DIM * idx_elem // INDEXER_COMPRESS
    return main_kv + idx_kv


def balance_ratio(avg_len: int, mamba_strategy: str = 'extra_buffer', spec: str = 'mtp',
                  ssm_dtype: str = 'bfloat16', indexer_dtype: str = 'fp8_e4m3') -> float:
    s, d = SLOTS[mamba_strategy], SPEC_SLOTS[spec]
    return (s + d) * state_bytes_per_slot(ssm_dtype) / (avg_len * kv_bytes_per_token(indexer_dtype, tp=1))


def memory_plan(gpu_key: str, quant: str, strategy: str = 'mtp', tp: int = 1,
                ple_offload=None, mem_frac=None, ssm_dtype: str = 'bfloat16',
                mamba_strategy: str = 'extra_buffer', avg_len: int = 9216) -> dict:
    gpu = GPUS[gpu_key]
    offload = default_ple_offload(quant, gpu_key) if ple_offload is None else ple_offload
    if mem_frac is None:
        if gpu_key == 'rtx5090' and strategy == 'mtp':
            mem_frac = 0.93
        elif gpu_key == 'dgx-spark' and quant == 'bf16':
            mem_frac = 0.70
        elif gpu_key == 'dgx-spark' and quant == 'fp8' and strategy != 'dflash2':
            mem_frac = 0.60
        else:
            mem_frac = gpu.default_mem_frac
    c = CKPT[quant]
    vram_w_bytes = (c['gpu_bytes'] if offload else c['total_bytes']) / tp
    if strategy == 'dflash2':
        vram_w_bytes += DFLASH2_DRAFT_BYTES
    host_ple_bytes = c['ple_bytes'] if offload else 0
    avail_bytes = (gpu.mib - CONTEXT_OVERHEAD_MIB) * MIB * mem_frac
    rest_bytes = avail_bytes - vram_w_bytes
    r_bal = balance_ratio(avg_len, mamba_strategy, strategy, ssm_dtype)
    kv_per_tok = kv_bytes_per_token('fp8_e4m3', tp=tp)
    slot_b = state_bytes_per_slot(ssm_dtype) / tp
    s_plus_d = SLOTS[mamba_strategy] + SPEC_SLOTS[strategy]
    if rest_bytes > 0:
        mamba_b = rest_bytes * r_bal / (1.0 + r_bal)
        kv_b = rest_bytes / (1.0 + r_bal)
        max_reqs = int(mamba_b / slot_b / s_plus_d)
        max_kv_tok = int(kv_b / kv_per_tok)
    else:
        max_reqs, max_kv_tok = 0, 0
    return {
        'gpu': gpu.name, 'quant': quant, 'strategy': strategy, 'tp': tp,
        'ple_offload': offload, 'mem_frac': mem_frac,
        'vram_weights_gib': vram_w_bytes / GIB,
        'host_ple_gib': host_ple_bytes / GIB,
        'rest_gib': rest_bytes / GIB,
        'fits': rest_bytes > 0,
        'balance_ratio': r_bal,
        'kv_per_tok_bytes': kv_per_tok,
        'slot_mib': slot_b / MIB,
        'max_reqs': max_reqs,
        'max_kv_tokens': max_kv_tok,
    }


def serve_command(gpu_key: str, quant: str, strategy: str = 'mtp', tp: int = 1,
                  ple_offload=None, mem_frac=None) -> str:
    offload = default_ple_offload(quant, gpu_key) if ple_offload is None else ple_offload
    lines = [
        f'sglang serve --model-path {CKPT[quant]["repo"]}',
        '--trust-remote-code',
        f'--tp {tp}',
        '--qsa-indexer-dtype fp8_e4m3',
        '--linear-attn-prefill-backend flashinfer',
        '--linear-attn-decode-backend flashinfer',
        '--mamba-ssm-dtype bfloat16',
    ]
    if gpu_key == 'dgx-spark' and quant == 'bf16':
        lines.append('--ple-offload-embedding --ple-offload-backend file')
        lines.append(f'--mem-fraction-static {mem_frac or 0.70}')
    elif gpu_key == 'rtx-pro-6000' and quant == 'nvfp4' and not offload:
        lines.append('--no-ple-offload-embedding')
        lines.append(f'--mem-fraction-static {mem_frac or 0.85} --chunked-prefill-size 8192')
    elif gpu_key == 'rtx5090':
        lines.append('--ple-offload-embedding')
        if strategy == 'mtp':
            lines.append(
                f'--mem-fraction-static {mem_frac or 0.93} --disable-radix-cache '
                '--max-total-tokens 16384 --max-running-requests 4 '
                '--chunked-prefill-size 512 --cuda-graph-max-bs-decode 4 '
                '--cuda-graph-backend-prefill disabled'
            )
        else:
            lines.append(
                f'--mem-fraction-static {mem_frac or 0.90} --max-total-tokens 32768 '
                '--max-running-requests 16 --chunked-prefill-size 2048 '
                '--cuda-graph-backend-prefill disabled'
            )
    elif offload:
        lines.append('--ple-offload-embedding')
        if mem_frac:
            lines.append(f'--mem-fraction-static {mem_frac}')
    else:
        lines.append('--no-ple-offload-embedding')
        if mem_frac:
            lines.append(f'--mem-fraction-static {mem_frac}')

    if strategy == 'mtp':
        lines.append('--speculative-algorithm NEXTN --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4')
    elif strategy == 'dflash2':
        lines.append(f'--speculative-algorithm DFLASH --speculative-draft-model-path {DFLASH2_REPO} --speculative-dflash-block-size 8 --speculative-draft-kv-cache-dtype bf16 --speculative-use-block-verification')

    lines.append('--reasoning-parser auto --tool-call-parser auto')
    lines.append('--host 0.0.0.0 --port 30000')
    return ' \\\n  '.join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description='SGL-26 Qwen4-35B-A3B 部署规划器')
    ap.add_argument('--gpu', choices=sorted(GPUS), default='h200')
    ap.add_argument('--quant', choices=sorted(CKPT), default='fp8')
    ap.add_argument('--strategy', choices=sorted(SPEC_SLOTS), default='mtp')
    ap.add_argument('--tp', type=int, default=1)
    ap.add_argument('--avg-len', type=int, default=9216)
    ap.add_argument('--ssm-dtype', choices=['bfloat16', 'float32'], default='bfloat16')
    ap.add_argument('--ple-offload', dest='ple_offload', action='store_true', default=None)
    ap.add_argument('--no-ple-offload', dest='ple_offload', action='store_false')
    ap.add_argument('--mem-frac', type=float, default=None)
    ap.add_argument('--cookbook', action='store_true', help='打印 SGLang Cookbook 实测记录')
    a = ap.parse_args(argv)

    if a.cookbook:
        print('SGLang Cookbook Qwen4-35B-A3B 实测记录（2026-12-11 核对）：')
        for name, val in COOKBOOK_RECORDS:
            print(f'  - {name}\n    {val}')
        return 0

    mamba_strat = 'radix_off' if (a.gpu == 'rtx5090' and a.strategy == 'mtp') else 'extra_buffer'
    r = memory_plan(a.gpu, a.quant, a.strategy, a.tp, a.ple_offload, a.mem_frac, a.ssm_dtype, mamba_strat, a.avg_len)
    print(f'卡型：{r["gpu"]} | 精度：{a.quant.upper()} | 投机：{a.strategy} | TP{a.tp}')
    print(f'PLE n-gram 放置：{"主机 RAM 卸载" if r["ple_offload"] else "留在 GPU"}（主机占 {r["host_ple_gib"]:.2f} GiB）')
    print(f'显存账（估算，mem_frac={r["mem_frac"]:.2f}）：每卡权重 {r["vram_weights_gib"]:.2f} GiB，剩余两池 {r["rest_gib"]:.2f} GiB')
    print(f'GDN+PLE 状态单槽（{a.ssm_dtype}）：{r["slot_mib"]:.2f} MiB | 主 KV(BF16)+Indexer(FP8)：{r["kv_per_tok_bytes"]/1024:.3f} KiB/tok（page_size={PAGE_SIZE_QSA}）')
    print(f'平衡配比（L={a.avg_len}，{mamba_strat}）：r={r["balance_ratio"]:.2f}')
    if r['fits']:
        print(f'平衡配比估算容量：约 {r["max_reqs"]} 并发，KV 约 {r["max_kv_tokens"]:,} token（估算）')
    else:
        print('结论：剩余显存为负，放不下；请开启 --ple-offload、换 NVFP4 或走 16 GB 分页专家方案')
    print()
    print(serve_command(a.gpu, a.quant, a.strategy, a.tp, a.ple_offload, a.mem_frac))
    return 0


if __name__ == '__main__':
    sys.exit(main())
