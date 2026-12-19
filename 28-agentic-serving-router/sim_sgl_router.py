#!/usr/bin/env python3
"""Offline CPU simulator for SGL-28: Agentic Serving & Prefix-Aware Routing.

Models four core mechanisms from SGLang Router (`sgl-router`, v1.0.0 baseline):
1. Approximate Radix Tree maintained inside the router + dual-threshold dynamic
   switching (`balance_abs_threshold`, `balance_rel_threshold`, `cache_threshold`)
   between cache-affinity routing and shortest-queue load balancing.
2. 8-worker cluster replay with realistic bursty Agentic traffic: shared hot
   repo/tool system prefixes, multi-turn tool-use pauses (triggering GPU->Host
   HiCache sink & warm pull), and 4-way parallel sub-agent/ToT branch fan-out.
3. Branch KV zero-copy page-table sharing vs naive recomputation across 1..16
   parallel branches sharing a common agent context prefix.
4. Tool-pause lifecycle break-even model (including quadratic attention prefill
   term) comparing GPU Pinning vs HiCache Host Offload/Prefetch vs Recompute.

Pure Python standard library; zero GPU or third-party dependencies.
"""

from __future__ import annotations

import argparse
import heapq
import math
import random
from collections import OrderedDict
from dataclasses import dataclass, field

# ---------------------------------------------------------------------------
# 1. Router-side Approximate Radix Tree (LPM over token chunks)
# ---------------------------------------------------------------------------


@dataclass
class ApproxNode:
    """Node in the router's approximate radix tree tracking tenant workers."""

    chunk: tuple[int, ...] = ()
    children: dict[int, ApproxNode] = field(default_factory=dict)
    tenants: dict[int, int] = field(default_factory=dict)  # worker_id -> last_ts


class ApproxRadixTree:
    """Lightweight shadow prefix tree maintained by `sgl-router`.

    Stores prefixes in fixed chunk granularity (e.g. 64 tokens per routing unit)
    to keep router CPU overhead sub-millisecond while accurately estimating
    worker-level longest prefix match (LPM).
    """

    def __init__(self, chunk_size: int = 64, max_entries: int = 16_000) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        self.chunk_size = chunk_size
        self.max_entries = max_entries
        self.root = ApproxNode()
        self._clock = 0
        self._entry_count = 0

    def _to_chunks(self, tokens: list[int]) -> list[tuple[int, ...]]:
        n = len(tokens) // self.chunk_size
        return [
            tuple(tokens[i * self.chunk_size : (i + 1) * self.chunk_size])
            for i in range(n)
        ]

    def insert(self, tokens: list[int], worker_id: int) -> None:
        """Record that `worker_id` has processed `tokens`."""
        self._clock += 1
        node = self.root
        for ch in self._to_chunks(tokens):
            key = hash(ch)
            nxt = node.children.get(key)
            if nxt is None:
                nxt = ApproxNode(chunk=ch)
                node.children[key] = nxt
            if worker_id not in nxt.tenants:
                self._entry_count += 1
            nxt.tenants[worker_id] = self._clock
            node = nxt
        if self._entry_count > self.max_entries:
            self.evict_stale(keep_fraction=0.75)

    def match_best_worker(
        self, tokens: list[int], allowed_workers: set[int] | None = None
    ) -> tuple[int | None, int, float]:
        """Return `(best_worker_id, matched_tokens, match_ratio)` by LPM."""
        chunks = self._to_chunks(tokens)
        if not chunks:
            return None, 0, 0.0

        node = self.root
        depth_by_worker: dict[int, int] = {}
        for matched_chunks, ch in enumerate(chunks, start=1):
            nxt = node.children.get(hash(ch))
            if nxt is None or nxt.chunk != ch:
                break
            for wid in nxt.tenants:
                if allowed_workers is None or wid in allowed_workers:
                    depth_by_worker[wid] = matched_chunks
            node = nxt

        if not depth_by_worker:
            return None, 0, 0.0

        best_w = max(depth_by_worker, key=lambda w: depth_by_worker[w])
        best_tokens = depth_by_worker[best_w] * self.chunk_size
        ratio = min(1.0, best_tokens / max(1, len(tokens)))
        return best_w, best_tokens, ratio

    def evict_stale(self, keep_fraction: float = 0.75) -> int:
        """Evict oldest tenant annotations across the shadow tree."""
        records: list[tuple[int, ApproxNode, int]] = []
        stack = list(self.root.children.values())
        while stack:
            n = stack.pop()
            for wid, ts in n.tenants.items():
                records.append((ts, n, wid))
            stack.extend(n.children.values())

        target = int(self.max_entries * keep_fraction)
        to_remove = max(0, len(records) - target)
        if to_remove == 0:
            return 0
        records.sort(key=lambda x: x[0])
        removed = 0
        for _, node, wid in records[:to_remove]:
            if wid in node.tenants:
                del node.tenants[wid]
                self._entry_count = max(0, self._entry_count - 1)
                removed += 1
        return removed


# ---------------------------------------------------------------------------
# 2. Worker Node with GPU RadixCache + Host HiCache & Queue Timing
# ---------------------------------------------------------------------------


class TieredPrefixCache:
    """Two-tier LRU block prefix cache (GPU HBM + Host DRAM HiCache)."""

    def __init__(
        self,
        gpu_capacity_tokens: int,
        hicache_capacity_tokens: int,
        block_size: int = 64,
    ) -> None:
        self.block_size = block_size
        self.gpu_cap_blocks = gpu_capacity_tokens // block_size
        self.host_cap_blocks = hicache_capacity_tokens // block_size
        self.gpu_blocks: OrderedDict[tuple[int, int], None] = OrderedDict()
        self.host_blocks: OrderedDict[tuple[int, int], None] = OrderedDict()

    def _prefix_keys(self, tokens: list[int]) -> list[tuple[int, int]]:
        """Chain-hashed prefix block keys preserving strict prefix semantics."""
        n = len(tokens) // self.block_size
        keys: list[tuple[int, int]] = []
        parent_h = 0
        for i in range(n):
            blk = tuple(tokens[i * self.block_size : (i + 1) * self.block_size])
            h = hash((parent_h, blk))
            keys.append((i, h))
            parent_h = h
        return keys

    def lookup_and_insert(self, tokens: list[int]) -> tuple[int, int, int]:
        """Return `(gpu_hit_tokens, host_hit_tokens, miss_tokens)` and promote."""
        keys = self._prefix_keys(tokens)
        gpu_hits = 0
        host_hits = 0
        prefix_alive = True

        for k in keys:
            if prefix_alive and k in self.gpu_blocks:
                self.gpu_blocks.move_to_end(k)
                gpu_hits += self.block_size
            elif prefix_alive and k in self.host_blocks:
                del self.host_blocks[k]
                self._put_gpu(k)
                host_hits += self.block_size
            else:
                prefix_alive = False
                self._put_gpu(k)

        miss_tokens = max(0, len(tokens) - gpu_hits - host_hits)
        return gpu_hits, host_hits, miss_tokens

    def _put_gpu(self, key: tuple[int, int]) -> None:
        if key in self.gpu_blocks:
            self.gpu_blocks.move_to_end(key)
            return
        self.gpu_blocks[key] = None
        if len(self.gpu_blocks) > self.gpu_cap_blocks:
            evicted_k, _ = self.gpu_blocks.popitem(last=False)
            if self.host_cap_blocks > 0:
                self._put_host(evicted_k)

    def _put_host(self, key: tuple[int, int]) -> None:
        if key in self.host_blocks:
            self.host_blocks.move_to_end(key)
            return
        self.host_blocks[key] = None
        if len(self.host_blocks) > self.host_cap_blocks:
            self.host_blocks.popitem(last=False)


class WorkerNode:
    """Simulated SGLang worker instance with GPU RadixCache, HiCache & queue."""

    def __init__(
        self,
        worker_id: int,
        gpu_cap_tokens: int = 24_576,
        hicache_cap_tokens: int = 262_144,
    ) -> None:
        self.worker_id = worker_id
        self.cache = TieredPrefixCache(gpu_cap_tokens, hicache_cap_tokens)
        self.finish_heap: list[float] = []
        self.prefill_free_at_ms: float = 0.0
        self.total_routed: int = 0
        self.peak_in_flight: int = 0

    def active_load(self, now_ms: float) -> int:
        while self.finish_heap and self.finish_heap[0] <= now_ms:
            heapq.heappop(self.finish_heap)
        return len(self.finish_heap)

    def execute(
        self,
        arrival_ms: float,
        tokens: list[int],
        decode_tokens: int,
    ) -> tuple[float, int, int, int]:
        """Run request on this worker; return `(ttft_ms, gpu_hit, host_hit, miss)`."""
        load = self.active_load(arrival_ms)
        gpu_hit, host_hit, miss = self.cache.lookup_and_insert(tokens)

        # Hardware latency model (H100 scale):
        # - GPU prefill compute: 9.5 ms per 1K uncached tokens
        # - Host HiCache PCIe Gen5 warm pull: 1.1 ms per 1K tokens
        # - Queue wait when worker prefill pipeline is busy + batch contention
        prefill_service_ms = (
            (miss / 1000.0) * 9.5
            + (host_hit / 1000.0) * 1.1
            + 3.0
        )
        contention_factor = 1.0 + 0.06 * max(0, load - 6)
        prefill_service_ms *= contention_factor

        start_ms = max(arrival_ms, self.prefill_free_at_ms)
        end_prefill_ms = start_ms + prefill_service_ms
        self.prefill_free_at_ms = end_prefill_ms
        ttft_ms = end_prefill_ms - arrival_ms

        decode_ms = decode_tokens * (13.0 + 0.45 * load)
        heapq.heappush(self.finish_heap, end_prefill_ms + decode_ms)
        self.total_routed += 1
        self.peak_in_flight = max(self.peak_in_flight, len(self.finish_heap))
        return ttft_ms, gpu_hit, host_hit, miss


# ---------------------------------------------------------------------------
# 3. SGLang Router with Four Policies & Bursty Skewed Agentic Workload
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AgentRequest:
    """Single LLM call inside a multi-turn or fanned-out Agent workflow."""

    req_id: int
    session_id: int
    arrival_ms: float
    tokens: list[int]
    decode_tokens: int
    is_branch: bool = False


@dataclass(frozen=True)
class RouterSimResult:
    """Cluster-level summary metrics for a routing policy."""

    policy_label: str
    requests: int
    gpu_hit_pct: float
    hicache_hit_pct: float
    total_hit_pct: float
    ttft_p50_ms: float
    ttft_p95_ms: float
    ttft_p99_ms: float
    imbalance_ratio: float
    peak_worker_queue: int
    lb_fallback_pct: float


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, math.ceil((p / 100.0) * len(s)) - 1))
    return s[idx]


def generate_agentic_workload(
    num_sessions: int = 72,
    seed: int = 2026,
) -> list[AgentRequest]:
    """Generate bursty skewed Agentic traffic with tool pauses & 4-way fan-outs.

    Traffic characteristics:
    - 1 hot shared coding-agent workspace prefix (2,048 tokens) used by a burst
      of 24 concurrent sub-agent sessions arriving within a 400 ms window,
      triggering hot-worker skew if routing ignores worker load.
    - 48 background multi-turn tool-use sessions with 1.8s-4.5s external tool
      pauses, causing GPU LRU eviction and HiCache host-DRAM warm pulls.
    - 4-way parallel Tree-of-Thought / Best-of-N branch fan-outs on hot sessions.
    """
    rng = random.Random(seed)
    hot_repo_prefix = [10_000 + i for i in range(2048)]
    bg_schemas = [[50_000 * (a + 1) + i for i in range(512)] for a in range(4)]

    events: list[AgentRequest] = []
    req_counter = 0

    # Group A: 24 hot-repo concurrent agent sessions with 4-way branch bursts
    for s in range(24):
        session_tag = [200_000 + s * 512 + i for i in range(512)]
        history = list(hot_repo_prefix) + session_tag
        t_ms = rng.uniform(50.0, 450.0)
        for turn in range(3):
            delta = [900_000 + s * 4096 + turn * 512 + i for i in range(384)]
            history = history + delta
            if turn == 1:
                # 4-way parallel sub-agent / ToT fan-out burst
                for b in range(4):
                    suffix = [
                        5_000_000 + s * 1000 + b * 128 + i for i in range(256)
                    ]
                    events.append(
                        AgentRequest(
                            req_id=req_counter,
                            session_id=s,
                            arrival_ms=t_ms + b * 1.5,
                            tokens=history + suffix,
                            decode_tokens=64,
                            is_branch=True,
                        )
                    )
                    req_counter += 1
                t_ms += rng.uniform(600.0, 1400.0)
            else:
                events.append(
                    AgentRequest(
                        req_id=req_counter,
                        session_id=s,
                        arrival_ms=t_ms,
                        tokens=list(history),
                        decode_tokens=56,
                        is_branch=False,
                    )
                )
                req_counter += 1
                t_ms += rng.uniform(280.0, 700.0)

    # Group B: 48 background multi-turn tool-use sessions with 1.8s-4.5s pauses
    for s in range(24, num_sessions):
        schema = bg_schemas[s % len(bg_schemas)]
        sess_ctx = [300_000 + s * 2048 + i for i in range(1536)]
        history = list(schema) + sess_ctx
        t_ms = rng.uniform(0.0, 2200.0)
        for turn in range(4):
            delta = [2_000_000 + s * 4096 + turn * 512 + i for i in range(384)]
            history = history + delta
            events.append(
                AgentRequest(
                    req_id=req_counter,
                    session_id=s,
                    arrival_ms=t_ms,
                    tokens=list(history),
                    decode_tokens=48,
                    is_branch=False,
                )
            )
            req_counter += 1
            # External tool pause long enough for GPU LRU churn -> HiCache rescue
            t_ms += rng.uniform(1800.0, 4500.0)

    events.sort(key=lambda r: (r.arrival_ms, r.req_id))
    return events


def simulate_router(
    policy: str,
    policy_label: str,
    num_workers: int = 8,
    cache_threshold: float = 0.30,
    balance_abs_threshold: int = 6,
    balance_rel_threshold: float = 1.35,
    gpu_cap_tokens: int = 24_576,
    hicache_cap_tokens: int = 262_144,
    seed: int = 2026,
) -> RouterSimResult:
    """Replay Agentic traffic across an 8-worker cluster under `policy`."""
    rng = random.Random(seed)
    requests = generate_agentic_workload(seed=seed)
    workers = [
        WorkerNode(
            worker_id=i,
            gpu_cap_tokens=gpu_cap_tokens,
            hicache_cap_tokens=hicache_cap_tokens,
        )
        for i in range(num_workers)
    ]
    tree = ApproxRadixTree(chunk_size=64, max_entries=24_000)

    total_tokens = 0
    total_gpu_hits = 0
    total_host_hits = 0
    ttfts: list[float] = []
    lb_fallbacks = 0

    for req in requests:
        loads = [w.active_load(req.arrival_ms) for w in workers]
        min_load = min(loads)
        max_load = max(loads)

        if policy == "random":
            chosen = rng.randrange(num_workers)
        elif policy == "shortest_queue":
            chosen = min(
                range(num_workers),
                key=lambda i: (loads[i], workers[i].prefill_free_at_ms),
            )
        elif policy == "pure_cache_aware":
            best_w, _, ratio = tree.match_best_worker(req.tokens)
            if best_w is not None and ratio >= cache_threshold:
                chosen = best_w
            else:
                chosen = min(
                    range(num_workers),
                    key=lambda i: (loads[i], workers[i].prefill_free_at_ms),
                )
        elif policy == "dual_threshold_radix":
            imbalanced = (max_load - min_load > balance_abs_threshold) and (
                max_load > balance_rel_threshold * max(1, min_load)
            )
            if imbalanced:
                lb_fallbacks += 1
                chosen = min(
                    range(num_workers),
                    key=lambda i: (loads[i], workers[i].prefill_free_at_ms),
                )
            else:
                best_w, _, ratio = tree.match_best_worker(req.tokens)
                if best_w is not None and ratio >= cache_threshold:
                    chosen = best_w
                else:
                    chosen = min(
                        range(num_workers),
                        key=lambda i: (loads[i], workers[i].prefill_free_at_ms),
                    )
        else:
            raise ValueError(f"Unknown routing policy: {policy}")

        ttft, g_hit, h_hit, _ = workers[chosen].execute(
            req.arrival_ms, req.tokens, req.decode_tokens
        )
        tree.insert(req.tokens, chosen)

        total_tokens += len(req.tokens)
        total_gpu_hits += g_hit
        total_host_hits += h_hit
        ttfts.append(ttft)

    routed_counts = [w.total_routed for w in workers]
    mean_routed = sum(routed_counts) / num_workers
    imbalance_ratio = max(routed_counts) / max(1.0, mean_routed)
    peak_q = max(w.peak_in_flight for w in workers)

    return RouterSimResult(
        policy_label=policy_label,
        requests=len(requests),
        gpu_hit_pct=100.0 * total_gpu_hits / max(1, total_tokens),
        hicache_hit_pct=100.0 * total_host_hits / max(1, total_tokens),
        total_hit_pct=100.0 * (total_gpu_hits + total_host_hits) / max(1, total_tokens),
        ttft_p50_ms=percentile(ttfts, 50),
        ttft_p95_ms=percentile(ttfts, 95),
        ttft_p99_ms=percentile(ttfts, 99),
        imbalance_ratio=imbalance_ratio,
        peak_worker_queue=peak_q,
        lb_fallback_pct=100.0 * lb_fallbacks / max(1, len(requests)),
    )


# ---------------------------------------------------------------------------
# 4. Parallel Branch KV Sharing (Zero-Copy Page Table vs Naive Recompute)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BranchSharingReport:
    """Memory and compute savings for N parallel branches sharing a prefix."""

    branches: int
    shared_prefix_tokens: int
    branch_suffix_tokens: int
    naive_kv_gib: float
    shared_kv_gib: float
    kv_saved_pct: float
    naive_prefill_ms: float
    shared_prefill_ms: float
    prefill_speedup: float


def compute_branch_sharing(
    branches: int,
    shared_prefix_tokens: int = 6144,
    branch_suffix_tokens: int = 384,
    kv_kib_per_tok: float = 64.0,
    prefill_ms_per_1k_tok: float = 9.5,
) -> BranchSharingReport:
    """Quantify zero-copy Radix page-table sharing for N-way Agent fan-out."""
    if branches <= 0:
        raise ValueError("branches must be positive")
    naive_tokens = branches * (shared_prefix_tokens + branch_suffix_tokens)
    shared_tokens = shared_prefix_tokens + branches * branch_suffix_tokens

    naive_kv_gib = (naive_tokens * kv_kib_per_tok) / (1024.0 * 1024.0)
    shared_kv_gib = (shared_tokens * kv_kib_per_tok) / (1024.0 * 1024.0)
    kv_saved_pct = 100.0 * (1.0 - shared_kv_gib / naive_kv_gib)

    naive_prefill_ms = (naive_tokens / 1000.0) * prefill_ms_per_1k_tok
    shared_prefill_ms = (shared_tokens / 1000.0) * prefill_ms_per_1k_tok
    speedup = naive_prefill_ms / shared_prefill_ms

    return BranchSharingReport(
        branches=branches,
        shared_prefix_tokens=shared_prefix_tokens,
        branch_suffix_tokens=branch_suffix_tokens,
        naive_kv_gib=naive_kv_gib,
        shared_kv_gib=shared_kv_gib,
        kv_saved_pct=kv_saved_pct,
        naive_prefill_ms=naive_prefill_ms,
        shared_prefill_ms=shared_prefill_ms,
        prefill_speedup=speedup,
    )


# ---------------------------------------------------------------------------
# 5. Tool-Use Pause Break-Even Model (GPU Pin vs HiCache Offload vs Recompute)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PauseBreakEvenReport:
    """Break-even analysis for keeping KV during external tool execution pause."""

    context_tokens: int
    kv_size_gib: float
    recompute_ms: float
    hicache_pull_ms: float
    pin_breakeven_sec: float
    hicache_speedup: float
    recommended_policy_5s_pause: str


def compute_tool_pause_breakeven(
    context_tokens: int,
    kv_kib_per_tok: float = 64.0,
    prefill_linear_ms_per_1k: float = 8.5,
    prefill_quad_ms_per_1k_sq: float = 0.14,
    pcie_bw_gib_s: float = 42.0,
    gpu_kv_pool_gib: float = 40.0,
    active_load_factor: float = 1.0,
) -> PauseBreakEvenReport:
    """Calculate break-even pause duration between GPU Pinning, HiCache, Recompute.

    Prefill compute includes both linear FFN/projection cost (`c1 * L`) and
    quadratic attention cost (`c2 * L^2`), while KV size grows linearly with `L`.
    Therefore both HiCache speedup and GPU-pin break-even time increase with `L`.
    """
    k = context_tokens / 1000.0
    kv_size_gib = (context_tokens * kv_kib_per_tok) / (1024.0 * 1024.0)
    recompute_ms = k * prefill_linear_ms_per_1k + (k * k) * prefill_quad_ms_per_1k_sq
    hicache_pull_ms = (kv_size_gib / pcie_bw_gib_s) * 1000.0

    cap_fraction = kv_size_gib / gpu_kv_pool_gib
    recompute_sec = recompute_ms / 1000.0
    pin_breakeven_sec = recompute_sec / max(1e-6, cap_fraction * active_load_factor)

    hicache_speedup = recompute_ms / max(0.01, hicache_pull_ms)
    if 5.0 < pin_breakeven_sec * 0.4:
        rec = "GPU Radix LRU"
    elif hicache_speedup > 2.5:
        rec = "HiCache Host Offload"
    else:
        rec = "Recompute"

    return PauseBreakEvenReport(
        context_tokens=context_tokens,
        kv_size_gib=kv_size_gib,
        recompute_ms=recompute_ms,
        hicache_pull_ms=hicache_pull_ms,
        pin_breakeven_sec=pin_breakeven_sec,
        hicache_speedup=hicache_speedup,
        recommended_policy_5s_pause=rec,
    )


# ---------------------------------------------------------------------------
# CLI presentation helpers
# ---------------------------------------------------------------------------


def print_router_comparison() -> None:
    print("=== Scenario 1: 8-Worker Agentic Cluster Routing Policy Comparison ===")
    configs = [
        ("random", "Random (Stateless)"),
        ("shortest_queue", "Shortest-Queue (Least-Load)"),
        ("pure_cache_aware", "Pure Cache-Aware (LPM Only)"),
        ("dual_threshold_radix", "SGLang Dual-Threshold Radix"),
    ]
    header = (
        f"{'Policy':<30} | {'GPU Hit':>8} | {'HiCache':>8} | {'Total Hit':>9} | "
        f"{'TTFT p50':>9} | {'TTFT p95':>9} | {'TTFT p99':>9} | {'Imbal':>6} | {'PeakQ':>5}"
    )
    print(header)
    print("-" * len(header))
    for pol, label in configs:
        r = simulate_router(pol, label)
        print(
            f"{r.policy_label:<30} | {r.gpu_hit_pct:>7.1f}% | {r.hicache_hit_pct:>7.1f}% | "
            f"{r.total_hit_pct:>8.1f}% | {r.ttft_p50_ms:>7.1f}ms | {r.ttft_p95_ms:>7.1f}ms | "
            f"{r.ttft_p99_ms:>7.1f}ms | {r.imbalance_ratio:>5.2f}x | {r.peak_worker_queue:>5d}"
        )
    print()


def print_threshold_sweep() -> None:
    print("=== Scenario 2: Dual-Threshold Sweep (abs_threshold, rel_threshold) ===")
    sweep = [
        ("Strict LB (abs=2, rel=1.10)", 2, 1.10),
        ("Tight LB (abs=4, rel=1.20)", 4, 1.20),
        ("Balanced (abs=6, rel=1.35)", 6, 1.35),
        ("Cache-First (abs=16, rel=1.60)", 16, 1.60),
        ("No LB Guard (abs=999, rel=99)", 999, 99.0),
    ]
    header = (
        f"{'Threshold Setting':<32} | {'Total Hit':>9} | {'LB Fallbk':>9} | "
        f"{'TTFT p50':>9} | {'TTFT p95':>9} | {'TTFT p99':>9} | {'Imbal':>6}"
    )
    print(header)
    print("-" * len(header))
    for label, abs_t, rel_t in sweep:
        r = simulate_router(
            "dual_threshold_radix",
            label,
            balance_abs_threshold=abs_t,
            balance_rel_threshold=rel_t,
        )
        print(
            f"{r.policy_label:<32} | {r.total_hit_pct:>8.1f}% | {r.lb_fallback_pct:>8.1f}% | "
            f"{r.ttft_p50_ms:>7.1f}ms | {r.ttft_p95_ms:>7.1f}ms | "
            f"{r.ttft_p99_ms:>7.1f}ms | {r.imbalance_ratio:>5.2f}x"
        )
    print()


def print_branch_table() -> None:
    print("=== Scenario 3: Parallel Branch KV Sharing (Prefix=6144, Suffix=384, 64 KiB/tok) ===")
    header = (
        f"{'Branches':>8} | {'Naive KV':>9} | {'Shared KV':>9} | "
        f"{'KV Saved':>9} | {'Naive Prefill':>13} | {'Shared Prefill':>14} | {'Speedup':>8}"
    )
    print(header)
    print("-" * len(header))
    for n in (1, 2, 4, 8, 16):
        b = compute_branch_sharing(n)
        print(
            f"{b.branches:>8d} | {b.naive_kv_gib:>7.2f} G | {b.shared_kv_gib:>7.2f} G | "
            f"{b.kv_saved_pct:>8.1f}% | {b.naive_prefill_ms:>11.1f}ms | "
            f"{b.shared_prefill_ms:>12.1f}ms | {b.prefill_speedup:>7.2f}x"
        )
    print()


def print_hicache_table() -> None:
    print("=== Scenario 4: Tool-Pause Break-Even (GPU 40G KV Pool, PCIe 42 GiB/s) ===")
    header = (
        f"{'Context':>9} | {'KV Size':>8} | {'Recompute':>10} | "
        f"{'HiCache Pull':>12} | {'Speedup':>8} | {'Pin Break-Even':>14} | {'5s Pause Policy':<22}"
    )
    print(header)
    print("-" * len(header))
    for ctx in (4096, 8192, 16384, 32768, 65536):
        rep = compute_tool_pause_breakeven(ctx)
        print(
            f"{rep.context_tokens:>9,} | {rep.kv_size_gib:>6.2f} G | "
            f"{rep.recompute_ms:>8.1f}ms | {rep.hicache_pull_ms:>10.1f}ms | "
            f"{rep.hicache_speedup:>7.2f}x | {rep.pin_breakeven_sec:>12.2f} s | "
            f"{rep.recommended_policy_5s_pause:<22}"
        )
    print()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="SGL-28 Agentic Serving & Prefix-Aware Router Simulator"
    )
    parser.add_argument(
        "--scenario",
        choices=("all", "router", "threshold", "branch", "hicache"),
        default="all",
        help="Simulation scenario to run",
    )
    args = parser.parse_args(argv)

    if args.scenario in ("all", "router"):
        print_router_comparison()
    if args.scenario in ("all", "threshold"):
        print_threshold_sweep()
    if args.scenario in ("all", "branch"):
        print_branch_table()
    if args.scenario in ("all", "hicache"):
        print_hicache_table()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
