"""SGL-24：混合 GDN 模型（Qwen3.8-27B / Qwen3.5-35B-A3B）的离线部署账本。

只用标准库，不依赖 GPU、torch 或 sglang 本体。覆盖三件能在 CPU 上算准的事：
  1. TP 头整除与安全集（全注意力 Q/KV 头 + GDN K/V 头的 split / replicate 结论）
  2. GDN 状态槽 + 全注意力 KV 的双账容量、平衡配比 r = (S + D) * state_bytes / (L * kv_bytes)
  3. MoE 模型的 EP 专家分配（均摊与取余）

与正文分工：本脚本不产出 sglang 启动命令，也不替代按张量核代际选 checkpoint 或 5090 实测 pin。
当某型号对应精度的 checkpoint 体积缺失（如未核实的 35B-A3B 量化体积）时，直接跳过容量计算，拒绝臆造数字。

用法：
  python3 plan.py --model qwen3.8-27b --gpu h20-96 --avg-len 9216 --spec eagle
  python3 plan.py --model qwen3.8-27b --gpu h200 --avg-len 9216 --spec eagle
  python3 plan.py --model qwen3.5-35b-a3b --gpu h200 --ep 8
"""
import argparse
import sys
from dataclasses import dataclass
from typing import Optional

GIB = 1 << 30
MIB = 1 << 20
CONTEXT_OVERHEAD_MIB = 800


@dataclass(frozen=True)
class GPU:
    name: str
    sm: int
    mib: int
    bw: float
    default_mem_frac: float


GPUS = {
    'b200': GPU('B200 180GB', 100, 183359, 8.0, 0.85),
    'h200': GPU('H200 141GB', 90, 143771, 4.8, 0.85),
    'h20-96': GPU('H20 96GB', 90, 97871, 4.0, 0.85),
    'h100': GPU('H100 80GB', 90, 81559, 3.35, 0.85),
    'a100-80': GPU('A100 80GB', 80, 81920, 2.0, 0.85),
    'l40s': GPU('L40S 48GB', 89, 46068, 0.86, 0.85),
    'rtx-pro-6000': GPU('RTX PRO 6000 96GB', 120, 97887, 1.79, 0.85),
    'dgx-spark': GPU('DGX Spark 128GB', 121, 131072, 0.27, 0.80),
    'rtx5090': GPU('RTX 5090 32GB', 120, 32607, 1.79, 0.90),
}


@dataclass(frozen=True)
class HybridModel:
    name: str
    hf_repo: str
    num_layers: int
    full_attn_interval: int
    hidden_size: int
    # Full attention
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    # Gated DeltaNet (linear attention)
    gdn_k_heads: int
    gdn_v_heads: int
    gdn_head_dim: int
    gdn_conv_kernel: int
    # Context & MoE
    max_position_embeddings: int
    num_experts: int = 0
    num_experts_per_tok: int = 0
    moe_intermediate_size: int = 0
    shared_expert_intermediate_size: int = 0
    # Verified checkpoint/runtime weight sizes in GB (10^9 B). None means unverified -> skip capacity.
    weights_gb: dict = None

    @property
    def full_attn_layers(self) -> int:
        return self.num_layers // self.full_attn_interval

    @property
    def gdn_layers(self) -> int:
        return self.num_layers - self.full_attn_layers

    @property
    def gdn_conv_dim(self) -> int:
        return 2 * self.gdn_k_heads * self.gdn_head_dim + self.gdn_v_heads * self.gdn_head_dim


# Anchored to HF config.json and book/24-qwen38-27b-deploy.md
MODELS = {
    'qwen3.8-27b': HybridModel(
        name='Qwen3.8-27B',
        hf_repo='Qwen/Qwen3.8-27B',
        num_layers=64,
        full_attn_interval=4,
        hidden_size=5120,
        num_q_heads=24,
        num_kv_heads=4,
        head_dim=256,
        gdn_k_heads=16,
        gdn_v_heads=48,
        gdn_head_dim=128,
        gdn_conv_kernel=4,
        max_position_embeddings=262144,
        weights_gb={
            'bf16': 55.56,
            'fp8': 30.87,
            'gptq-int4': 30.24,
            'nvfp4': 16.5,          # runtime weight size per SGLang Cookbook
            'nvfp4-bf16-head': 19.7,
        },
    ),
    'qwen3.5-35b-a3b': HybridModel(
        name='Qwen3.5-35B-A3B',
        hf_repo='Qwen/Qwen3.5-35B-A3B',
        num_layers=40,
        full_attn_interval=4,
        hidden_size=2048,
        num_q_heads=16,
        num_kv_heads=2,
        head_dim=256,
        gdn_k_heads=16,
        gdn_v_heads=32,
        gdn_head_dim=128,
        gdn_conv_kernel=4,
        max_position_embeddings=262144,
        num_experts=256,
        num_experts_per_tok=8,
        moe_intermediate_size=512,
        shared_expert_intermediate_size=512,
        weights_gb={
            'bf16': None,
            'fp8': None,
            'nvfp4': None,
        },
    ),
}

SLOTS = {
    'extra_buffer': 5,
    'extra_buffer_lazy': 4,
    'no_buffer': 3,
    'radix_off': 1,
}

SPEC_SLOTS = {
    'none': 0,
    'eagle': 4,     # built-in MTP head (3 steps / top-k 1 / 4 draft tokens)
    'dspark': 8,    # block 7 + 1
    'dflash2': 8,   # block 8
}

DRAFT_WEIGHTS_GB = {
    'none': 0.0,
    'eagle': 0.0,
    'dspark': 3.71,
    'dflash2': 3.85,
}


def state_bytes_per_slot(model: HybridModel, ssm_dtype: str = 'float32') -> int:
    """Single GDN state slot size in bytes (SSM state + BF16 conv state)."""
    ssm_elem = 4 if ssm_dtype == 'float32' else 2
    ssm = model.gdn_layers * model.gdn_v_heads * model.gdn_head_dim * model.gdn_head_dim * ssm_elem
    conv = model.gdn_layers * (model.gdn_conv_kernel - 1) * model.gdn_conv_dim * 2
    return ssm + conv


def kv_bytes_per_token(model: HybridModel, kv_dtype: str = 'fp8', tp: int = 1) -> int:
    """Per-rank KV bytes per token for full-attention layers."""
    heads_per_rank = max(1, model.num_kv_heads // tp)
    elem = 1 if kv_dtype == 'fp8' else 2
    return 2 * model.full_attn_layers * heads_per_rank * model.head_dim * elem


def tp_head_check(model: HybridModel, candidates=(1, 2, 4, 8, 16)) -> list[dict]:
    """Check head divisibility across TP sizes for both full-attention and GDN layers.

    Mirrors SGLang qwen3_5.py: Q heads and GDN K/V heads must divide evenly by TP;
    KV heads either divide evenly (split) or replicate when TP is a multiple of num_kv_heads.
    """
    rows = []
    for tp in candidates:
        q_ok = model.num_q_heads % tp == 0
        gdn_k_ok = model.gdn_k_heads % tp == 0
        gdn_v_ok = model.gdn_v_heads % tp == 0
        if model.num_kv_heads >= tp and model.num_kv_heads % tp == 0:
            kv_mode = 'split'
            kv_per_rank = model.num_kv_heads // tp
            kv_ok = True
        elif tp > model.num_kv_heads and tp % model.num_kv_heads == 0:
            kv_mode = 'replicate'
            kv_per_rank = 1
            kv_ok = True
        else:
            kv_mode = 'invalid'
            kv_per_rank = 0
            kv_ok = False
        safe = q_ok and kv_ok and gdn_k_ok and gdn_v_ok
        rows.append({
            'tp': tp,
            'safe': safe,
            'q_per_rank': model.num_q_heads // tp if q_ok else 0,
            'kv_mode': kv_mode,
            'kv_per_rank': kv_per_rank,
            'gdn_k_per_rank': model.gdn_k_heads // tp if gdn_k_ok else 0,
            'gdn_v_per_rank': model.gdn_v_heads // tp if gdn_v_ok else 0,
        })
    return rows


def safe_tp_set(model: HybridModel, candidates=(1, 2, 4, 8, 16)) -> list[int]:
    return [r['tp'] for r in tp_head_check(model, candidates) if r['safe']]


def ep_expert_distribution(model: HybridModel, ep: int) -> dict:
    """Compute per-rank expert assignment for MoE models (even split + remainder)."""
    if ep <= 0:
        raise ValueError(f'ep must be positive, got {ep}')
    if model.num_experts <= 0:
        return {'is_moe': False, 'ep': ep, 'per_rank': [], 'even': True}
    base, rem = divmod(model.num_experts, ep)
    per_rank = [base + (1 if i < rem else 0) for i in range(ep)]
    return {
        'is_moe': True,
        'ep': ep,
        'total_experts': model.num_experts,
        'active_per_tok': model.num_experts_per_tok,
        'min_per_rank': min(per_rank),
        'max_per_rank': max(per_rank),
        'remainder': rem,
        'even': rem == 0,
        'per_rank': per_rank,
    }


def balance_ratio(
    model: HybridModel,
    avg_len: int,
    strategy: str = 'extra_buffer',
    spec: str = 'none',
    ssm_dtype: str = 'float32',
    kv_dtype: str = 'fp8',
    replay_ring: bool = False,
    skip_decode_lock: bool = False,
) -> float:
    """Compute balanced --mamba-full-memory-ratio = (S + D) * state_bytes / (L * kv_bytes)."""
    s = SLOTS[strategy]
    if skip_decode_lock and strategy in ('extra_buffer', 'extra_buffer_lazy'):
        s -= 1
    d = 0 if replay_ring else SPEC_SLOTS[spec]
    return (s + d) * state_bytes_per_slot(model, ssm_dtype) / (avg_len * kv_bytes_per_token(model, kv_dtype, tp=1))


def pool_budget_bytes(
    model: HybridModel,
    gpu: GPU,
    precision: str,
    tp: int = 1,
    mem_frac: Optional[float] = None,
    spec: str = 'none',
) -> Optional[float]:
    """Remaining bytes for GDN state pool + KV pool per rank. Returns None if weight size is unverified."""
    w_gb = model.weights_gb.get(precision)
    if w_gb is None:
        return None
    frac = mem_frac if mem_frac is not None else gpu.default_mem_frac
    avail_bytes = (gpu.mib - CONTEXT_OVERHEAD_MIB) * MIB * frac
    weight_bytes = (w_gb * 1e9) / tp + DRAFT_WEIGHTS_GB[spec] * 1e9
    return avail_bytes - weight_bytes


def dual_pool_capacity(
    model: HybridModel,
    rest_bytes: float,
    ratio: float,
    strategy: str = 'extra_buffer',
    spec: str = 'none',
    ssm_dtype: str = 'float32',
    kv_dtype: str = 'fp8',
    tp: int = 1,
    replay_ring: bool = False,
    skip_decode_lock: bool = False,
) -> dict:
    """Split remaining pool bytes into GDN state pool and full-attention KV pool."""
    if rest_bytes <= 0:
        return {
            'mamba_bytes': 0.0,
            'kv_bytes': 0.0,
            'total_slots': 0,
            'max_reqs': 0,
            'max_kv_tokens': 0,
        }
    mamba_bytes = rest_bytes * ratio / (1.0 + ratio)
    kv_bytes = rest_bytes / (1.0 + ratio)
    slot_bytes = state_bytes_per_slot(model, ssm_dtype) / tp
    kv_per_tok = kv_bytes_per_token(model, kv_dtype, tp=tp)
    s = SLOTS[strategy]
    if skip_decode_lock and strategy in ('extra_buffer', 'extra_buffer_lazy'):
        s -= 1
    d = 0 if replay_ring else SPEC_SLOTS[spec]
    total_slots = int(mamba_bytes / slot_bytes)
    max_reqs = int(mamba_bytes / slot_bytes / (s + d))
    max_kv_tokens = int(kv_bytes / kv_per_tok)
    return {
        'mamba_bytes': mamba_bytes,
        'kv_bytes': kv_bytes,
        'total_slots': total_slots,
        'max_reqs': max_reqs,
        'max_kv_tokens': max_kv_tokens,
    }


def report(a: argparse.Namespace) -> int:
    model = MODELS[a.model]
    gpu = GPUS[a.gpu]
    precision = a.precision or ('nvfp4' if gpu.sm >= 100 and model.weights_gb.get('nvfp4') is not None else 'fp8')
    mem_frac = a.mem_frac if a.mem_frac is not None else gpu.default_mem_frac

    sb = state_bytes_per_slot(model, a.ssm_dtype)
    kvb = kv_bytes_per_token(model, a.kv, tp=1)
    equiv_tok = sb / kvb
    s = SLOTS[a.strategy] - (1 if a.skip_decode_lock and a.strategy in ('extra_buffer', 'extra_buffer_lazy') else 0)
    d = 0 if a.replay_ring else SPEC_SLOTS[a.spec]
    r_bal = balance_ratio(
        model, a.avg_len, a.strategy, a.spec, a.ssm_dtype, a.kv, a.replay_ring, a.skip_decode_lock
    )

    print(f'模型：{model.name}（{model.hf_repo}）')
    print(f'层拆分：{model.num_layers} 层 = {model.gdn_layers} GDN + {model.full_attn_layers} 全注意力（间隔 {model.full_attn_interval}）')
    print(f'GDN 单槽状态（{a.ssm_dtype}）：{sb / 1e6:.1f} MB（conv_dim={model.gdn_conv_dim}）')
    print(f'全注意力每 token KV（{a.kv}，TP1）：{kvb / 1024:.0f} KiB，单槽折合约 {equiv_tok:.0f} token')
    print(f'每请求状态槽：S={s}（{a.strategy}）+ D={d}（spec={a.spec}{", replay_ring" if a.replay_ring else ""}）= {s + d}')
    print(f'平衡配比（L={a.avg_len}）：--mamba-full-memory-ratio {r_bal:.2f}（引擎默认 0.90）')

    print('\nTP 头整除与安全集：')
    for row in tp_head_check(model):
        status = 'SAFE' if row['safe'] else 'UNSAFE'
        print(
            f"  TP={row['tp']:2d} [{status:6s}] "
            f"Q/rank={row['q_per_rank']:2d}  KV={row['kv_mode']:9s}({row['kv_per_rank']}/rank)  "
            f"GDN K/rank={row['gdn_k_per_rank']:2d}  V/rank={row['gdn_v_per_rank']:2d}"
        )
    print(f'  安全 TP 集合：{safe_tp_set(model)}')

    if model.num_experts > 0:
        ep = ep_expert_distribution(model, a.ep)
        even_note = '均摊' if ep['even'] else f"不均摊（余 {ep['remainder']}，每 rank {ep['min_per_rank']}–{ep['max_per_rank']}）"
        print(f"\nMoE EP 专家分配（EP={ep['ep']}）：共 {ep['total_experts']} 专家，每次激活 {ep['active_per_tok']}，每 rank {ep['max_per_rank']} 个（{even_note}）")

    print(f'\n双账容量（{gpu.name}，TP{a.tp}，{precision}，mem_frac={mem_frac:.2f}）：')
    rest = pool_budget_bytes(model, gpu, precision, tp=a.tp, mem_frac=mem_frac, spec=a.spec)
    if rest is None:
        print(f'  跳过容量计算：{model.name} 的 {precision} checkpoint 体积未核实，拒绝臆造数字。')
        return 0
    if rest <= 0:
        print(f'  两池合计：{rest / GIB:.1f} GiB（不足，放不下权重）')
        return 0

    print(f'  两池合计：约 {rest / GIB:.1f} GiB（估算）')
    for label, ratio in (('引擎默认 r=0.90', 0.90), (f'平衡值 r={r_bal:.2f}', r_bal)):
        cap = dual_pool_capacity(
            model, rest, ratio, a.strategy, a.spec, a.ssm_dtype, a.kv, a.tp, a.replay_ring, a.skip_decode_lock
        )
        req_by_kv = cap['max_kv_tokens'] / a.avg_len
        print(
            f"  {label}：状态池约 {cap['mamba_bytes'] / GIB:.1f} GiB（约 {cap['max_reqs']} 并发），"
            f"KV 池约 {cap['kv_bytes'] / GIB:.1f} GiB（约 {cap['max_kv_tokens']:,} token，按 L={a.avg_len} 约 {req_by_kv:.0f} 条）"
        )
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description='SGL-24 混合 GDN 模型离线账本（Qwen3.8-27B / Qwen3.5-35B-A3B）')
    p.add_argument('--model', choices=sorted(MODELS), default='qwen3.8-27b')
    p.add_argument('--gpu', choices=sorted(GPUS), default='h200')
    p.add_argument('--precision', choices=['bf16', 'fp8', 'gptq-int4', 'nvfp4', 'nvfp4-bf16-head'])
    p.add_argument('--tp', type=int, default=1)
    p.add_argument('--ep', type=int, default=8, help='MoE 专家并行度（仅 MoE 模型打印）')
    p.add_argument('--avg-len', type=int, default=9216, help='平均请求总长度（输入 + 输出）')
    p.add_argument('--strategy', choices=sorted(SLOTS), default='extra_buffer')
    p.add_argument('--spec', choices=sorted(SPEC_SLOTS), default='none')
    p.add_argument('--ssm-dtype', choices=['float32', 'bfloat16'], default='float32')
    p.add_argument('--kv', choices=['fp8', 'bf16'], default='fp8')
    p.add_argument('--mem-frac', type=float, help='显式 --mem-fraction-static')
    p.add_argument('--replay-ring', action='store_true', help='--enable-linear-replayssm-spec（D 归零）')
    p.add_argument('--skip-decode-lock', action='store_true', help='SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK=1（extra_buffer 省 1 槽）')
    a = p.parse_args(argv)
    return report(a)


if __name__ == '__main__':
    sys.exit(main())
