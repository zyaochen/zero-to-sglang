#!/usr/bin/env python3
"""Pure-stdlib CPU simulator for SGL-30:
PrefillAdder 4-Budget Accounting & In-Batch Prefix Caching, NanoFlow Intra-Device
Heterogeneous Pipeline & Ablation Ledger, TBO/SBO MoE Overlap + EPLB Greedy
Replica Placement + Context Parallel Zigzag / LSE Merge, and TVM FFI Symbolic
TensorMatcher + SGLang entry_points Lazy Plugin Discovery.

Baseline: Python 3.10+ stdlib only.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Sequence


# ---------------------------------------------------------------------------
# 1. PrefillAdder 4-Budget Accounting, Schedule Policies & In-Batch Prefix Dedup
# ---------------------------------------------------------------------------

CLIP_MAX_NEW_TOKENS = 4096


@dataclass
class PrefillRequest:
    req_id: str
    prompt_tokens: int
    cached_prefix_tokens: int
    max_new_tokens: int
    arrival_processed_tokens: int = 0
    prefix_group: str | None = None
    extended_tokens: int = 0

    @property
    def uncached_remaining(self) -> int:
        return max(0, self.prompt_tokens - self.cached_prefix_tokens - self.extended_tokens)


@dataclass
class BudgetState:
    rem_input_tokens: int
    rem_chunk_tokens: int
    cur_rem_tokens: int
    rem_total_tokens: int
    page_size: int = 16


def paged_align(tokens: int, page_size: int) -> int:
    if tokens <= 0:
        return 0
    return math.ceil(tokens / page_size) * page_size


def prefill_adder_try_add(
    req: PrefillRequest, budget: BudgetState
) -> tuple[str, int, int]:
    """Simulate SGLang PrefillAdder 4-budget accounting for a single request.

    Returns (status, chunk_extend_tokens, kv_tokens_committed).
    status in {"CONTINUE", "NO_TOKEN", "OTHER"}.
    NOTE: When chunked prefill fills rem_chunk_tokens, the request IS committed
    even though the returned status is "OTHER" (or "NO_TOKEN").
    """
    extend_len = req.uncached_remaining
    if extend_len == 0:
        return "CONTINUE", 0, 0

    clipped_output = min(req.max_new_tokens, CLIP_MAX_NEW_TOKENS)
    if budget.rem_chunk_tokens <= 0:
        return "OTHER", 0, 0

    # Decide whether full request fits in current chunk budget or must be chunked
    is_final_chunk = extend_len <= budget.rem_chunk_tokens
    take = extend_len if is_final_chunk else budget.rem_chunk_tokens
    reserved_output = clipped_output if is_final_chunk else 0

    paged_ext = paged_align(take, budget.page_size)
    need_kv = paged_ext + reserved_output
    if need_kv > budget.rem_total_tokens or paged_ext > budget.cur_rem_tokens:
        return "NO_TOKEN", 0, 0
    if take > budget.rem_input_tokens:
        # Shrink to remaining input budget as intermediate chunk
        take = budget.rem_input_tokens
        if take <= 0:
            return "OTHER", 0, 0
        is_final_chunk = False
        reserved_output = 0
        paged_ext = paged_align(take, budget.page_size)
        need_kv = paged_ext
        if need_kv > budget.rem_total_tokens or paged_ext > budget.cur_rem_tokens:
            return "NO_TOKEN", 0, 0

    # Commit the request chunk to the batch
    req.extended_tokens += take
    budget.rem_input_tokens -= take
    budget.rem_chunk_tokens -= take
    budget.cur_rem_tokens -= paged_ext
    budget.rem_total_tokens -= need_kv

    if budget.rem_total_tokens <= 0 or budget.cur_rem_tokens <= 0:
        return "NO_TOKEN", take, need_kv
    if not is_final_chunk or budget.rem_chunk_tokens <= 0 or budget.rem_input_tokens <= 0:
        return "OTHER", take, need_kv
    return "CONTINUE", take, need_kv


def in_batch_prefix_dedup_savings(
    num_reqs: int, shared_prefix: int, unique_suffix: int, min_prefix: int = 32
) -> dict[str, float]:
    """Quantify temporary_deprioritized in-batch prefix caching compute savings."""
    naive_tokens = num_reqs * (shared_prefix + unique_suffix)
    if shared_prefix >= min_prefix and num_reqs > 1:
        # 1 leader computes shared_prefix + unique_suffix; (N-1) followers hit radix cache
        dedup_tokens = (shared_prefix + unique_suffix) + (num_reqs - 1) * unique_suffix
    else:
        dedup_tokens = naive_tokens
    saved_pct = 100.0 * (naive_tokens - dedup_tokens) / naive_tokens
    return {
        "naive_tokens": float(naive_tokens),
        "dedup_tokens": float(dedup_tokens),
        "saved_pct": saved_pct,
    }


def hrrn_priority(req: PrefillRequest, current_processed_tokens: int) -> float:
    """HRRN response ratio R = 1 + W / max(1, U)."""
    wait_tokens = max(0, current_processed_tokens - req.arrival_processed_tokens)
    uncached = max(1, req.uncached_remaining)
    return 1.0 + wait_tokens / uncached


# ---------------------------------------------------------------------------
# 2. NanoFlow Intra-Device Heterogeneous Pipeline Cost Model & Ablation
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class NanoFlowSpec:
    model_name: str
    params_b: float          # Total dense parameters in billions
    layers: int
    hidden_dim: int
    num_gpus: int
    gpu_tflops: float        # Dense BF16/FP16 TFLOPS per GPU
    hbm_bw_gb_s: float       # HBM bandwidth per GPU (GB/s)
    net_bw_gb_s: float       # Unidirectional collective BW per GPU (GB/s)
    dtype_bytes: int = 2


def nanoflow_cost_model(
    spec: NanoFlowSpec,
    batch_dense: int,
    kv_read_gb_per_gpu: float,
    gemm_retention_with_mem: float = 0.80,
    mem_retention_with_gemm: float = 0.80,
) -> dict[str, float]:
    """Compute T_compute, T_mem, T_net, T_R ratio, sequential vs NanoFlow overlapped time."""
    total_flops = 2.0 * batch_dense * (spec.params_b * 1e9)
    t_compute_ms = (total_flops / (spec.num_gpus * spec.gpu_tflops * 1e12)) * 1e3

    # Per-GPU memory traffic: weight shard + KV cache reads
    weight_gb_per_gpu = (spec.params_b * 1e9 * spec.dtype_bytes / spec.num_gpus) / 1e9
    mem_gb = weight_gb_per_gpu + kv_read_gb_per_gpu
    t_mem_ms = (mem_gb / spec.hbm_bw_gb_s) * 1e3

    # TP All-Reduce communication across all layers: 4 * N_GPU * B * D * S_type * L / (N_GPU * NetBW)
    net_bytes_per_gpu = (
        4.0 * batch_dense * spec.hidden_dim * spec.dtype_bytes * spec.layers
    )
    t_net_ms = ((net_bytes_per_gpu / 1e9) / spec.net_bw_gb_s) * 1e3

    t_r = t_mem_ms / t_compute_ms
    t_floor_ms = max(t_compute_ms, t_mem_ms, t_net_ms)
    t_serial_ms = t_compute_ms + (kv_read_gb_per_gpu / spec.hbm_bw_gb_s) * 1e3 + t_net_ms

    # Co-scheduled nano-batch effective time accounting for SM quota interference
    # Front half overlaps GEMM + Decode Attn + AllReduce; back half overlaps FFN + AllReduce
    kv_only_ms = (kv_read_gb_per_gpu / spec.hbm_bw_gb_s) * 1e3
    overlap_budget_ms = max(
        t_compute_ms / gemm_retention_with_mem * 0.88,
        kv_only_ms / mem_retention_with_gemm,
        t_net_ms,
    )
    # Theoretical throughput ceiling per GPU: Compute_group / (2 * P * N_GPU)
    q_per_gpu_tok_s = (spec.gpu_tflops * 1e12) / (2.0 * spec.params_b * 1e9)
    achieved_tok_s_per_gpu = (batch_dense / (overlap_budget_ms / 1e3)) / spec.num_gpus

    return {
        "t_compute_ms": t_compute_ms,
        "t_mem_ms": t_mem_ms,
        "t_net_ms": t_net_ms,
        "t_r": t_r,
        "t_floor_ms": t_floor_ms,
        "t_serial_ms": t_serial_ms,
        "t_nanoflow_ms": overlap_budget_ms,
        "speedup_vs_serial": t_serial_ms / overlap_budget_ms,
        "q_ceiling_tok_s_gpu": q_per_gpu_tok_s,
        "achieved_tok_s_gpu": achieved_tok_s_per_gpu,
        "peak_util_pct": 100.0 * achieved_tok_s_per_gpu / q_per_gpu_tok_s,
    }


def nanoflow_ablation_ledger() -> list[tuple[str, float, str]]:
    """Reference ablation proving gain comes strictly from heterogeneous overlap, not splitting."""
    return [
        ("Serial baseline (no split)", 1.000, "Tensor Core ~60% idle during Attn & TP Comm"),
        ("Nano-batch split ONLY (no overlap)", 0.868, "-13.2%: smaller GEMM tiles hurt efficiency"),
        ("Nano-batch + Network overlap only", 1.070, "+7.0%: TP All-Reduce hidden under GEMM"),
        ("Nano-batch + Net & Mem overlap", 1.170, "+17.0% vs split-free baseline (up to 68.5% ceiling)"),
    ]


# ---------------------------------------------------------------------------
# 3. TBO Decode Inflection, EPLB Greedy Placement & Context Parallel Zigzag / LSE
# ---------------------------------------------------------------------------

def tbo_decode_benefit_pct(tokens_per_gpu: int) -> float:
    """Piecewise model of Two-Batch Overlap (TBO) Decode throughput delta vs tokens/GPU.

    Captures the empirical inflection around 64-128 tokens/GPU:
    - 32 tok/GPU: -27.0% (splitting into two 16-tok micro-batches starves Tensor Core & doubles launch)
    - 64 tok/GPU: -4.0%
    - 128 tok/GPU: +11.5%
    - 256 tok/GPU: +25.5%
    """
    anchors = [(16, -34.0), (32, -27.0), (64, -4.0), (128, 11.5), (256, 25.5), (512, 29.0)]
    if tokens_per_gpu <= anchors[0][0]:
        return anchors[0][1]
    if tokens_per_gpu >= anchors[-1][0]:
        return anchors[-1][1]
    for (x0, y0), (x1, y1) in zip(anchors, anchors[1:]):
        if x0 <= tokens_per_gpu <= x1:
            t = (tokens_per_gpu - x0) / (x1 - x0)
            return y0 + t * (y1 - y0)
    return 0.0


def eplb_greedy_replicas(
    expert_loads: Sequence[float], extra_slots: int
) -> dict[str, object]:
    """EPLB greedy replica placement: always add 1 replica to argmax(w_e / r_e)."""
    n = len(expert_loads)
    replicas = [1] * n
    for _ in range(extra_slots):
        best_e = max(range(n), key=lambda e: expert_loads[e] / replicas[e])
        replicas[best_e] += 1
    per_replica_loads = [
        expert_loads[e] / replicas[e] for e in range(n) for _ in range(replicas[e])
    ]
    before_bal = (sum(expert_loads) / n) / max(expert_loads)
    after_bal = (sum(per_replica_loads) / len(per_replica_loads)) / max(per_replica_loads)
    return {
        "replicas": replicas,
        "before_balance": before_bal,
        "after_balance": after_bal,
        "max_load_before": max(expert_loads),
        "max_load_after": max(per_replica_loads),
    }


def cp_zigzag_balance(seq_len: int, cp_size: int) -> dict[str, float]:
    """Compare naive contiguous split vs Zigzag 2*cp_size pairing for causal Prefill CP."""
    # Naive split: rank r gets chunk r of size S/cp; causal FLOPs proportional to sum of positions
    chunk_naive = seq_len // cp_size
    naive_work = []
    for r in range(cp_size):
        start = r * chunk_naive
        end = start + chunk_naive
        # sum_{t=start}^{end-1} (t + 1)
        naive_work.append((end * (end + 1) - start * (start + 1)) / 2.0)

    # Zigzag split: 2*cp_size chunks; rank r pairs chunk r with chunk (2*cp_size - 1 - r)
    num_chunks = 2 * cp_size
    chunk_zz = seq_len // num_chunks
    zz_work = []
    for r in range(cp_size):
        c1, c2 = r, num_chunks - 1 - r
        w = 0.0
        for c in (c1, c2):
            s = c * chunk_zz
            e = s + chunk_zz
            w += (e * (e + 1) - s * (s + 1)) / 2.0
        zz_work.append(w)

    return {
        "naive_imbalance": max(naive_work) / (sum(naive_work) / cp_size),
        "zigzag_imbalance": max(zz_work) / (sum(zz_work) / cp_size),
    }


def decode_cp_lse_merge(
    q: Sequence[float],
    keys: Sequence[Sequence[float]],
    values: Sequence[Sequence[float]],
    cp_size: int,
) -> tuple[list[float], float]:
    """Exact Decode Context Parallel attention merge via global logsumexp rescaling.

    Returns (merged_output, max_abs_error_vs_full_attention).
    """
    d = len(q)
    scale = 1.0 / math.sqrt(d)

    def full_attn(ks: Sequence[Sequence[float]], vs: Sequence[Sequence[float]]) -> tuple[list[float], float]:
        scores = [sum(qi * ki for qi, ki in zip(q, k)) * scale for k in ks]
        m = max(scores)
        exps = [math.exp(s - m) for s in scores]
        denom = sum(exps)
        lse = m + math.log(denom)
        out = [0.0] * len(vs[0])
        for w, v in zip(exps, vs):
            p = w / denom
            for j, vj in enumerate(v):
                out[j] += p * vj
        return out, lse

    ref_out, _ = full_attn(keys, values)

    # Split KV across cp_size ranks
    chunk = len(keys) // cp_size
    local_outs: list[list[float]] = []
    local_lses: list[float] = []
    for r in range(cp_size):
        s = r * chunk
        e = len(keys) if r == cp_size - 1 else (r + 1) * chunk
        o_r, lse_r = full_attn(keys[s:e], values[s:e])
        local_outs.append(o_r)
        local_lses.append(lse_r)

    # Global logsumexp merge: O = sum_r exp(L_r - L_global) * O_r
    max_l = max(local_lses)
    global_lse = max_l + math.log(sum(math.exp(lr - max_l) for lr in local_lses))
    merged = [0.0] * len(values[0])
    for o_r, lse_r in zip(local_outs, local_lses):
        alpha = math.exp(lse_r - global_lse)
        for j, oj in enumerate(o_r):
            merged[j] += alpha * oj

    max_err = max(abs(a - b) for a, b in zip(ref_out, merged))
    return merged, max_err


# ---------------------------------------------------------------------------
# 4. TVM FFI Symbolic TensorMatcher & SGLang entry_points Lazy Plugin Registry
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TensorDesc:
    name: str
    shape: tuple[int, ...]
    dtype: str
    device: str
    stream_id: int
    contiguous: bool = True


class SymbolicTensorMatcher:
    """Pure-Python model of TVM FFI symbolic dimension/dtype/device/stream checks."""

    def __init__(self) -> None:
        self.sym_dims: dict[str, int] = {}
        self.expected_device: str | None = None
        self.expected_stream: int | None = None

    def match(
        self,
        t: TensorDesc,
        dim_specs: Sequence[str | int],
        *,
        dtype: str,
        require_contiguous: bool = True,
    ) -> None:
        if t.dtype != dtype:
            raise ValueError(f"{t.name}: dtype mismatch ({t.dtype} != {dtype})")
        if require_contiguous and not t.contiguous:
            raise ValueError(f"{t.name}: tensor must be contiguous")
        if len(t.shape) != len(dim_specs):
            raise ValueError(f"{t.name}: rank mismatch ({len(t.shape)} != {len(dim_specs)})")
        if self.expected_device is None:
            self.expected_device = t.device
            self.expected_stream = t.stream_id
        else:
            if t.device != self.expected_device:
                raise ValueError(f"{t.name}: cross-device mismatch ({t.device} != {self.expected_device})")
            if t.stream_id != self.expected_stream:
                raise ValueError(
                    f"{t.name}: CUDA stream mismatch ({t.stream_id} != {self.expected_stream})"
                )
        for dim_val, spec in zip(t.shape, dim_specs):
            if isinstance(spec, int):
                if dim_val != spec:
                    raise ValueError(f"{t.name}: dim {dim_val} != expected {spec}")
            else:
                if spec in self.sym_dims and self.sym_dims[spec] != dim_val:
                    raise ValueError(
                        f"{t.name}: symbolic dim '{spec}' conflict ({dim_val} != {self.sym_dims[spec]})"
                    )
                self.sym_dims[spec] = dim_val


@dataclass
class EntryPointSpec:
    group: str
    name: str
    target: str
    loader: Callable[[], str]
    requires_pkg: str | None = None


@dataclass
class LazyPluginRegistry:
    """Model SGLang's 3 entry_points groups with env-var gating & lazy loading."""

    entry_points: list[EntryPointSpec]
    installed_pkgs: set[str] = field(default_factory=set)
    loaded_modules: list[str] = field(default_factory=list)

    def discover_and_activate(
        self,
        group: str,
        allow_env: str | None = None,
    ) -> list[str]:
        allowed = (
            {x.strip() for x in allow_env.split(",") if x.strip()}
            if allow_env is not None
            else None
        )
        activated: list[str] = []
        for ep in self.entry_points:
            if ep.group != group:
                continue
            if allowed is not None and ep.name not in allowed:
                continue
            if ep.requires_pkg is not None and ep.requires_pkg not in self.installed_pkgs:
                continue
            self.loaded_modules.append(ep.target)
            activated.append(ep.loader())
        return activated


# ---------------------------------------------------------------------------
# CLI Report
# ---------------------------------------------------------------------------

def main() -> None:
    print("=== 1. PrefillAdder 4-Budget Accounting & In-Batch Prefix Caching ===")
    budget = BudgetState(
        rem_input_tokens=4096,
        rem_chunk_tokens=2048,
        cur_rem_tokens=8192,
        rem_total_tokens=16384,
        page_size=16,
    )
    r1 = PrefillRequest("req-long", prompt_tokens=3000, cached_prefix_tokens=0, max_new_tokens=512)
    st1, take1, kv1 = prefill_adder_try_add(r1, budget)
    print(
        f"Chunk 1 ({r1.req_id}): status={st1}, extended={take1}, kv_committed={kv1} "
        f"(intermediate chunk reserves 0 output; rem_chunk={budget.rem_chunk_tokens})"
    )
    # Next iteration refills chunk budget
    budget.rem_chunk_tokens = 2048
    budget.rem_input_tokens = 4096
    st2, take2, kv2 = prefill_adder_try_add(r1, budget)
    print(
        f"Chunk 2 ({r1.req_id}): status={st2}, extended={take2}, kv_committed={kv2} "
        f"(final chunk includes paged_ext + 512 output)"
    )

    ibp = in_batch_prefix_dedup_savings(num_reqs=4, shared_prefix=4096, unique_suffix=1024)
    print(
        f"In-batch prefix dedup (4 reqs x [4096 shared + 1024 suffix]): "
        f"{int(ibp['naive_tokens'])} -> {int(ibp['dedup_tokens'])} tok (-{ibp['saved_pct']:.1f}% compute)"
    )

    print("\n=== 2. NanoFlow Intra-Device Heterogeneous Pipeline (LLaMA-2 70B, 8x H100) ===")
    spec = NanoFlowSpec(
        model_name="LLaMA-2-70B",
        params_b=70.0,
        layers=80,
        hidden_dim=8192,
        num_gpus=8,
        gpu_tflops=989.0,
        hbm_bw_gb_s=3350.0,
        net_bw_gb_s=450.0,
    )
    nf = nanoflow_cost_model(spec, batch_dense=2048, kv_read_gb_per_gpu=42.0)
    print(
        f"B_dense=2048: T_comp={nf['t_compute_ms']:.2f} ms, T_mem={nf['t_mem_ms']:.2f} ms "
        f"(T_R={nf['t_r']:.2f}), T_net={nf['t_net_ms']:.2f} ms"
    )
    print(
        f"  Serial={nf['t_serial_ms']:.2f} ms -> NanoFlow={nf['t_nanoflow_ms']:.2f} ms "
        f"({nf['speedup_vs_serial']:.2f}x), "
        f"Q_ceil={nf['q_ceiling_tok_s_gpu']:.0f} tok/s/GPU, "
        f"achieved={nf['achieved_tok_s_gpu']:.0f} ({nf['peak_util_pct']:.1f}% peak)"
    )
    for label, factor, note in nanoflow_ablation_ledger():
        print(f"  Ablation | {label:36s}: {factor:.3f}x  ({note})")

    print("\n=== 3. TBO Decode Inflection, EPLB Greedy Placement & Context Parallel ===")
    for b in (32, 64, 128, 256):
        print(f"  TBO Decode {b:3d} tok/GPU -> throughput delta: {tbo_decode_benefit_pct(b):+.1f}%")

    loads = [420.0, 260.0, 140.0, 90.0, 60.0, 50.0, 40.0, 40.0]
    eplb = eplb_greedy_replicas(loads, extra_slots=4)
    print(
        f"EPLB (8 experts + 4 replicas): replicas={eplb['replicas']}, "
        f"balance(mean/max) {eplb['before_balance']:.3f} -> {eplb['after_balance']:.3f}, "
        f"max_load {eplb['max_load_before']:.1f} -> {eplb['max_load_after']:.1f}"
    )

    zz = cp_zigzag_balance(seq_len=32768, cp_size=8)
    print(
        f"Prefill CP=8 (32K causal): naive max/mean={zz['naive_imbalance']:.2f}x -> "
        f"Zigzag 2*CP max/mean={zz['zigzag_imbalance']:.2f}x"
    )
    q = [0.3, -0.5, 0.8, 0.2]
    keys = [[math.sin(i + j * 0.7) for j in range(4)] for i in range(64)]
    vals = [[math.cos(i * 0.4 + j) for j in range(4)] for i in range(64)]
    _, lse_err = decode_cp_lse_merge(q, keys, vals, cp_size=4)
    print(f"Decode CP=4 global LSE merge max abs error vs full attn: {lse_err:.3e}")

    print("\n=== 4. TVM FFI Symbolic TensorMatcher & SGLang Lazy Plugin Registry ===")
    matcher = SymbolicTensorMatcher()
    matcher.match(TensorDesc("x", (128, 4096), "bf16", "cuda:0", 7), ("M", "K"), dtype="bf16")
    matcher.match(TensorDesc("w", (4096, 1024), "bf16", "cuda:0", 7), ("K", "N"), dtype="bf16")
    print(f"TVM FFI matched symbolic dims: {matcher.sym_dims}, stream={matcher.expected_stream}")

    reg = LazyPluginRegistry(
        entry_points=[
            EntryPointSpec("sglang.srt.platforms", "custom_npu", "npu_pkg.platform:activate", lambda: "npu:activated", "npu_sdk"),
            EntryPointSpec("sglang.srt.plugins", "custom_quant", "quant_pkg.plugin:register", lambda: "quant:registered"),
            EntryPointSpec("sglang.srt.plugins", "heavy_unused", "heavy_pkg.gpu:register", lambda: "heavy:registered"),
            EntryPointSpec("sglang.serve_backends", "edge_gw", "edge_pkg.gw:create", lambda: "edge_gw:ready"),
        ],
        installed_pkgs=set(),  # npu_sdk not installed -> skipped without importing!
    )
    p1 = reg.discover_and_activate("sglang.srt.platforms", allow_env="custom_npu")
    p2 = reg.discover_and_activate("sglang.srt.plugins", allow_env="custom_quant")
    p3 = reg.discover_and_activate("sglang.serve_backends")
    print(
        f"Activated -> platforms={p1}, plugins={p2}, backends={p3} | "
        f"loaded_modules={reg.loaded_modules}"
    )


if __name__ == "__main__":
    main()
