#!/usr/bin/env python3
"""Pure-stdlib CPU simulator for SGL-29:
Inference Determinism, Layer-Wise Precision Alignment, AIPerf Capacity
Benchmarking (Pareto frontier + auditable Goodput), and Multi-Stream Trace
Interval-Union Attribution.

Baseline: Python 3.10+ stdlib only (no third-party dependencies).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Sequence


# ---------------------------------------------------------------------------
# 1. Floating-Point Non-Associativity & Greedy Margin Flip Ledger
# ---------------------------------------------------------------------------

def demo_fp_non_associativity() -> dict[str, float | bool]:
    """Demonstrate IEEE-754 floating-point non-associativity under reordered reduction."""
    a, b, c = 1e16, -1e16, 1.0
    left = (a + b) + c
    right = a + (b + c)

    # Realistic attention-style dot-product reduction order drift
    vals = [1.0e3, 1.0e-4, -1.0e3, 2.5e-4, 3.3e-4, -1.2e-4]
    seq_sum = 0.0
    for v in vals:
        seq_sum += v
    # Pairwise / split-K reduction order (e.g. different batch kernel path)
    split_sum = (vals[0] + vals[2]) + (vals[1] + vals[3]) + (vals[4] + vals[5])
    return {
        "left_assoc": left,
        "right_assoc": right,
        "exact_equal": left == right,
        "seq_sum": seq_sum,
        "split_sum": split_sum,
        "reduction_drift": abs(seq_sum - split_sum),
    }


@dataclass(frozen=True)
class GreedyFlipReport:
    margin: float
    perturbation: float
    top1_flipped: bool
    ref_top1: int
    test_top1: int


def simulate_greedy_margin_flip(
    margin: float, perturbation: float
) -> GreedyFlipReport:
    """Check whether a tiny logit perturbation flips greedy argmax."""
    ref_logits = [10.0 + margin, 10.0, 6.5, 4.2]
    # Perturb top-1 slightly down and top-2 slightly up (worst-case half each)
    test_logits = [
        ref_logits[0] - 0.6 * perturbation,
        ref_logits[1] + 0.6 * perturbation,
        ref_logits[2] + 0.1 * perturbation,
        ref_logits[3] - 0.1 * perturbation,
    ]
    ref_top1 = max(range(len(ref_logits)), key=lambda i: ref_logits[i])
    test_top1 = max(range(len(test_logits)), key=lambda i: test_logits[i])
    return GreedyFlipReport(
        margin=margin,
        perturbation=perturbation,
        top1_flipped=(ref_top1 != test_top1),
        ref_top1=ref_top1,
        test_top1=test_top1,
    )


# ---------------------------------------------------------------------------
# 2. Layer-Wise Alignment Metrics & Teacher-Forcing Binary Search Localization
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class AlignmentMetrics:
    max_abs_err: float
    mae: float
    rel_l2: float
    cosine_sim: float
    kl_div: float
    top1_match: bool
    ref_margin: float
    allclose: bool


def _softmax(xs: Sequence[float]) -> list[float]:
    m = max(xs)
    exps = [math.exp(x - m) for x in xs]
    s = sum(exps)
    return [e / s for e in exps]


def compute_alignment_metrics(
    ref: Sequence[float],
    test: Sequence[float],
    *,
    atol: float = 1e-2,
    rtol: float = 1e-2,
    eps: float = 1e-12,
) -> AlignmentMetrics:
    """Compute joint numerical and distributional alignment metrics for next-token logits."""
    if len(ref) != len(test) or not ref:
        raise ValueError("ref and test must be non-empty sequences of equal length")

    diffs = [abs(t - r) for r, t in zip(ref, test)]
    max_abs = max(diffs)
    mae = sum(diffs) / len(diffs)
    diff_l2 = math.sqrt(sum((t - r) ** 2 for r, t in zip(ref, test)))
    ref_l2 = math.sqrt(sum(r * r for r in ref))
    test_l2 = math.sqrt(sum(t * t for t in test))
    rel_l2 = diff_l2 / (ref_l2 + eps)
    dot = sum(r * t for r, t in zip(ref, test))
    cosine_sim = dot / ((ref_l2 * test_l2) + eps)

    p = _softmax(ref)
    q = _softmax(test)
    kl_div = sum(pi * math.log((pi + eps) / (qi + eps)) for pi, qi in zip(p, q))

    ranked = sorted(enumerate(ref), key=lambda kv: kv[1], reverse=True)
    ref_top1 = ranked[0][0]
    ref_margin = ranked[0][1] - ranked[1][1] if len(ranked) > 1 else float("inf")
    test_top1 = max(range(len(test)), key=lambda i: test[i])

    allclose = all(
        abs(t - r) <= atol + rtol * abs(r) for r, t in zip(ref, test)
    )
    return AlignmentMetrics(
        max_abs_err=max_abs,
        mae=mae,
        rel_l2=rel_l2,
        cosine_sim=cosine_sim,
        kl_div=kl_div,
        top1_match=(ref_top1 == test_top1),
        ref_margin=ref_margin,
        allclose=allclose,
    )


def binary_search_first_divergent_layer(
    layer_rel_l2: Sequence[float], threshold: float
) -> tuple[int | None, int]:
    """Locate the first layer whose relative L2 exceeds threshold via binary search.

    Returns (first_bad_layer_idx_or_None, probes_used).
    """
    n = len(layer_rel_l2)
    lo, hi = 0, n - 1
    ans: int | None = None
    probes = 0
    while lo <= hi:
        mid = (lo + hi) // 2
        probes += 1
        if layer_rel_l2[mid] > threshold:
            ans = mid
            hi = mid - 1
        else:
            lo = mid + 1
    return ans, probes


def decompose_quantization_error(
    fp_ref: Sequence[float],
    quant_ref: Sequence[float],
    serving_out: Sequence[float],
) -> dict[str, float]:
    """Split quantization discrepancy into scheme loss vs serving implementation error."""
    scheme = compute_alignment_metrics(fp_ref, quant_ref)
    impl = compute_alignment_metrics(quant_ref, serving_out)
    total = compute_alignment_metrics(fp_ref, serving_out)
    return {
        "scheme_rel_l2": scheme.rel_l2,
        "scheme_kl": scheme.kl_div,
        "impl_rel_l2": impl.rel_l2,
        "impl_kl": impl.kl_div,
        "total_rel_l2": total.rel_l2,
        "total_kl": total.kl_div,
    }


# ---------------------------------------------------------------------------
# 3. Long-Context KV Ledger, Auditable Percentiles, Goodput & Pareto Frontier
# ---------------------------------------------------------------------------

def kv_bytes_per_token(
    num_layers: int, num_kv_heads: int, head_dim: int, dtype_bytes: int
) -> int:
    """Compute per-token KV cache bytes: 2 * L * H_kv * d_head * bytes."""
    return 2 * num_layers * num_kv_heads * head_dim * dtype_bytes


def linear_percentile(values: Sequence[float], p: float) -> float:
    """Auditable linear-interpolation percentile (0 <= p <= 100)."""
    if not values:
        raise ValueError("values must not be empty")
    if not (0.0 <= p <= 100.0):
        raise ValueError("p must be within [0, 100]")
    s = sorted(values)
    if len(s) == 1:
        return float(s[0])
    idx = (p / 100.0) * (len(s) - 1)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return float(s[lo])
    frac = idx - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


@dataclass(frozen=True)
class RequestRecord:
    req_id: int
    benchmark_phase: str
    error: str | None
    cancelled: bool
    ttft_ms: float
    tpot_ms: float
    output_tokens: int
    start_s: float
    end_s: float


@dataclass(frozen=True)
class BenchmarkSummary:
    total_records: int
    valid_records: int
    good_records: int
    good_request_fraction: float
    goodput_req_s: float
    output_tok_s: float
    ttft_p50_ms: float
    ttft_p99_ms: float
    tpot_p50_ms: float
    tpot_p99_ms: float


def summarize_requests(
    records: Iterable[RequestRecord],
    *,
    ttft_slo_ms: float,
    tpot_slo_ms: float,
    slice_start_s: float | None = None,
    slice_end_s: float | None = None,
) -> BenchmarkSummary:
    """Filter profiling requests, compute linear percentiles and dual-reported Goodput."""
    all_recs = list(records)
    valid = [
        r
        for r in all_recs
        if r.benchmark_phase == "profiling"
        and r.error is None
        and not r.cancelled
        and (slice_start_s is None or r.start_s >= slice_start_s)
        and (slice_end_s is None or r.end_s <= slice_end_s)
    ]
    if not valid:
        raise ValueError("No valid profiling records after filtering")

    span_s = max(r.end_s for r in valid) - min(r.start_s for r in valid)
    span_s = max(span_s, 1e-6)
    good = [
        r for r in valid if r.ttft_ms <= ttft_slo_ms and r.tpot_ms <= tpot_slo_ms
    ]
    ttfts = [r.ttft_ms for r in valid]
    tpots = [r.tpot_ms for r in valid]
    total_out_toks = sum(r.output_tokens for r in valid)
    return BenchmarkSummary(
        total_records=len(all_recs),
        valid_records=len(valid),
        good_records=len(good),
        good_request_fraction=len(good) / len(valid),
        goodput_req_s=len(good) / span_s,
        output_tok_s=total_out_toks / span_s,
        ttft_p50_ms=linear_percentile(ttfts, 50.0),
        ttft_p99_ms=linear_percentile(ttfts, 99.0),
        tpot_p50_ms=linear_percentile(tpots, 50.0),
        tpot_p99_ms=linear_percentile(tpots, 99.0),
    )


@dataclass(frozen=True)
class SweepPoint:
    concurrency: int
    throughput_tok_s: float
    p99_tpot_ms: float
    good_fraction: float


def pareto_frontier(points: Sequence[SweepPoint]) -> list[SweepPoint]:
    """Return non-dominated points (maximize throughput_tok_s, minimize p99_tpot_ms)."""
    frontier: list[SweepPoint] = []
    for p in points:
        dominated = any(
            (q.throughput_tok_s >= p.throughput_tok_s and q.p99_tpot_ms <= p.p99_tpot_ms)
            and (
                q.throughput_tok_s > p.throughput_tok_s
                or q.p99_tpot_ms < p.p99_tpot_ms
            )
            for q in points
        )
        if not dominated:
            frontier.append(p)
    return sorted(frontier, key=lambda x: x.concurrency)


# ---------------------------------------------------------------------------
# 4. Multi-Stream Trace Interval-Union Attribution & Kernel Fusion Impact
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class KernelEvent:
    name: str
    stream: int
    start_us: float
    end_us: float

    @property
    def dur_us(self) -> float:
        return self.end_us - self.start_us


def merge_intervals_us(intervals: Sequence[tuple[float, float]]) -> float:
    """Compute exact total duration of the union of closed intervals."""
    if not intervals:
        return 0.0
    ordered = sorted(intervals, key=lambda iv: (iv[0], iv[1]))
    cur_s, cur_e = ordered[0]
    total = 0.0
    for s, e in ordered[1:]:
        if s <= cur_e:
            if e > cur_e:
                cur_e = e
        else:
            total += cur_e - cur_s
            cur_s, cur_e = s, e
    total += cur_e - cur_s
    return total


def analyze_trace_events(events: Sequence[KernelEvent]) -> dict[str, float]:
    """Compare naive raw kernel sum vs true multi-stream interval union."""
    if not events:
        raise ValueError("events must not be empty")
    span_us = max(e.end_us for e in events) - min(e.start_us for e in events)
    raw_sum_us = sum(e.dur_us for e in events)
    union_us = merge_intervals_us([(e.start_us, e.end_us) for e in events])
    overlap_us = raw_sum_us - union_us
    return {
        "span_us": span_us,
        "raw_sum_us": raw_sum_us,
        "union_us": union_us,
        "overlap_us": overlap_us,
        "raw_pct_of_span": 100.0 * raw_sum_us / span_us,
        "union_pct_of_span": 100.0 * union_us / span_us,
    }


def moe_padding_fusion_ledger(
    base_align_us: float = 6.53,
    separate_fill_us: float = 1.31,
    layers: int = 48,
    step_e2e_us: float = 5700.0,
) -> dict[str, float]:
    """Quantify fusing at::fill into sgl_moe_align_block_size(..., True)."""
    before_kernel = base_align_us + separate_fill_us
    after_kernel = base_align_us
    kernel_reduction_pct = 100.0 * (before_kernel - after_kernel) / before_kernel
    step_saved_us = separate_fill_us * layers
    e2e_speedup_pct = 100.0 * step_saved_us / (step_e2e_us - step_saved_us)
    return {
        "before_kernel_us": before_kernel,
        "after_kernel_us": after_kernel,
        "saved_per_call_us": separate_fill_us,
        "kernel_reduction_pct": kernel_reduction_pct,
        "step_saved_us": step_saved_us,
        "e2e_gain_pct": e2e_speedup_pct,
    }


# ---------------------------------------------------------------------------
# CLI Report
# ---------------------------------------------------------------------------

def main() -> None:
    print("=== 1. IEEE-754 Non-Associativity & Greedy Margin Flip ===")
    fp = demo_fp_non_associativity()
    print(
        f"(1e16 + -1e16) + 1.0 = {fp['left_assoc']} vs "
        f"1e16 + (-1e16 + 1.0) = {fp['right_assoc']} (equal={fp['exact_equal']})"
    )
    print(
        f"Reduction order drift: seq={fp['seq_sum']:.10e}, "
        f"split={fp['split_sum']:.10e}, diff={fp['reduction_drift']:.3e}"
    )
    for margin in (0.85, 0.05, 0.001):
        rep = simulate_greedy_margin_flip(margin=margin, perturbation=0.0015)
        print(
            f"  margin={rep.margin:6.3f}, drift={rep.perturbation:.4f} -> "
            f"ref_top1={rep.ref_top1}, test_top1={rep.test_top1}, flipped={rep.top1_flipped}"
        )

    print("\n=== 2. Teacher-Forcing Binary Search & Quantization Error Split ===")
    # 32-layer model: layers 0..18 quiet (~1e-4), layer 19 injects RoPE/Norm drift (>1e-2)
    layer_errs = [0.0002 + 0.0001 * i for i in range(19)] + [
        0.025 * (1.08 ** (i - 19)) for i in range(19, 32)
    ]
    bad_layer, probes = binary_search_first_divergent_layer(layer_errs, threshold=0.01)
    print(
        f"32-layer localization (threshold rel_l2=0.01): "
        f"first_bad_layer={bad_layer}, probes={probes} (linear worst-case=32)"
    )

    fp_ref = [10.05, 9.85, 7.20, 5.10, 3.40, 1.20]
    quant_ref = [10.01, 9.87, 7.18, 5.13, 3.38, 1.22]
    serving_buggy = [9.72, 9.95, 7.12, 5.20, 3.30, 1.35]
    qsplit = decompose_quantization_error(fp_ref, quant_ref, serving_buggy)
    print(
        f"Quantization split -> scheme rel_l2={qsplit['scheme_rel_l2']:.4f} "
        f"(KL={qsplit['scheme_kl']:.5f}) | "
        f"impl rel_l2={qsplit['impl_rel_l2']:.4f} (KL={qsplit['impl_kl']:.5f}) | "
        f"total rel_l2={qsplit['total_rel_l2']:.4f}"
    )

    print("\n=== 3. Long-Context KV Ledger, Goodput & Pareto Frontier ===")
    kv_tok_bf16 = kv_bytes_per_token(32, 8, 128, 2)
    kv_tok_fp8 = kv_bytes_per_token(32, 8, 128, 1)
    print(
        f"32L / 8 KV heads / 128d -> BF16: {kv_tok_bf16 // 1024} KiB/tok "
        f"(32K ctx = {kv_tok_bf16 * 32768 / (1024**3):.2f} GiB) | "
        f"FP8: {kv_tok_fp8 // 1024} KiB/tok "
        f"(32K ctx = {kv_tok_fp8 * 32768 / (1024**3):.2f} GiB)"
    )

    # Synthetic profiling records (including 2 warmup + 1 error + 1 cancelled + 20 valid)
    recs = [
        RequestRecord(0, "warmup", None, False, 420.0, 28.0, 128, 0.0, 4.0),
        RequestRecord(1, "warmup", None, False, 310.0, 22.0, 128, 0.5, 3.8),
        RequestRecord(2, "profiling", "timeout", False, 900.0, 60.0, 0, 5.0, 6.0),
        RequestRecord(3, "profiling", None, True, 180.0, 18.0, 40, 5.2, 6.1),
    ]
    for i in range(20):
        ttft = 110.0 + i * 18.0 + (220.0 if i >= 18 else 0.0)
        tpot = 16.0 + i * 1.1 + (18.0 if i == 19 else 0.0)
        recs.append(
            RequestRecord(
                10 + i, "profiling", None, False, ttft, tpot, 256, 10.0 + i * 0.4, 15.0 + i * 0.4
            )
        )
    summ = summarize_requests(recs, ttft_slo_ms=500.0, tpot_slo_ms=40.0)
    print(
        f"Auditable profiling filter: total={summ.total_records}, valid={summ.valid_records}, "
        f"good={summ.good_records} ({summ.good_request_fraction*100:.1f}%), "
        f"goodput={summ.goodput_req_s:.2f} req/s, out={summ.output_tok_s:.1f} tok/s"
    )
    print(
        f"  TTFT P50={summ.ttft_p50_ms:.1f} ms / P99={summ.ttft_p99_ms:.1f} ms | "
        f"TPOT P50={summ.tpot_p50_ms:.1f} ms / P99={summ.tpot_p99_ms:.1f} ms"
    )

    sweep = [
        SweepPoint(4, 380.0, 18.2, 1.00),
        SweepPoint(8, 720.0, 21.5, 1.00),
        SweepPoint(16, 1310.0, 28.4, 0.98),
        SweepPoint(32, 2180.0, 39.2, 0.95),
        SweepPoint(48, 2090.0, 56.8, 0.62),  # Dominated by conc=32!
        SweepPoint(64, 2240.0, 74.5, 0.35),
    ]
    pf = pareto_frontier(sweep)
    dropped = [p.concurrency for p in sweep if p not in pf]
    print(
        "Pareto frontier concurrencies:",
        [p.concurrency for p in pf],
        "| dropped dominated:",
        dropped,
    )

    print("\n=== 4. Multi-Stream Trace Interval-Union vs Raw Sum & MoE Padding Fusion ===")
    events = [
        KernelEvent("gemm_qkv", 0, 0.0, 42.0),
        KernelEvent("allreduce_comm", 1, 12.0, 58.0),
        KernelEvent("flash_attn", 0, 45.0, 88.0),
        KernelEvent("moe_align_fill", 1, 60.0, 67.84),
        KernelEvent("gemm_mlp", 0, 90.0, 120.0),
    ]
    tr = analyze_trace_events(events)
    print(
        f"Span={tr['span_us']:.2f} us | raw_sum={tr['raw_sum_us']:.2f} us "
        f"({tr['raw_pct_of_span']:.1f}% -> OVERCOUNT!) | "
        f"interval_union={tr['union_us']:.2f} us ({tr['union_pct_of_span']:.1f}%)"
    )
    moe = moe_padding_fusion_ledger()
    print(
        f"MoE padding fusion: {moe['before_kernel_us']:.2f} us -> {moe['after_kernel_us']:.2f} us "
        f"(-{moe['saved_per_call_us']:.2f} us / -{moe['kernel_reduction_pct']:.1f}% kernel, "
        f"step -{moe['step_saved_us']:.1f} us, E2E +{moe['e2e_gain_pct']:.2f}%)"
    )


if __name__ == "__main__":
    main()
