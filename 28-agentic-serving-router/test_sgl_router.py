"""Unit tests for 28-agentic-serving-router/sim_sgl_router.py (SGL-28)."""

from __future__ import annotations

import unittest

from sim_sgl_router import (
    ApproxRadixTree,
    TieredPrefixCache,
    WorkerNode,
    compute_branch_sharing,
    compute_tool_pause_breakeven,
    generate_agentic_workload,
    main,
    simulate_router,
)


class TestApproxRadixTree(unittest.TestCase):
    def test_insert_and_lpm_match(self) -> None:
        tree = ApproxRadixTree(chunk_size=16, max_entries=1000)
        p1 = list(range(1, 129))  # 8 chunks
        p2 = list(range(1, 65)) + list(range(900, 964))  # shares 4 chunks
        tree.insert(p1, worker_id=2)
        tree.insert(p2, worker_id=5)

        w, matched, ratio = tree.match_best_worker(p1[:112] + list(range(5000, 5016)))
        self.assertEqual(w, 2)
        self.assertEqual(matched, 112)
        self.assertAlmostEqual(ratio, 112 / 128, places=4)

    def test_allowed_workers_filter(self) -> None:
        tree = ApproxRadixTree(chunk_size=16)
        seq = list(range(1, 97))
        tree.insert(seq, worker_id=0)
        tree.insert(seq[:64], worker_id=3)
        w, matched, _ = tree.match_best_worker(seq, allowed_workers={3, 4})
        self.assertEqual(w, 3)
        self.assertEqual(matched, 64)

    def test_evict_stale_reduces_entry_count(self) -> None:
        tree = ApproxRadixTree(chunk_size=16, max_entries=20)
        for i in range(10):
            tree.insert([i * 1000 + j for j in range(64)], worker_id=i % 4)
        self.assertLessEqual(tree._entry_count, 20)

    def test_invalid_chunk_size_raises(self) -> None:
        with self.assertRaises(ValueError):
            ApproxRadixTree(chunk_size=0)


class TestTieredPrefixCacheAndWorker(unittest.TestCase):
    def test_gpu_hit_and_hicache_offload_warm_pull(self) -> None:
        cache = TieredPrefixCache(
            gpu_capacity_tokens=128, hicache_capacity_tokens=512, block_size=64
        )
        seq_a = list(range(1, 129))
        seq_b = list(range(1000, 1128))

        g1, h1, m1 = cache.lookup_and_insert(seq_a)
        self.assertEqual((g1, h1, m1), (0, 0, 128))

        # seq_b fills GPU (128 tok), pushing seq_a blocks down to Host HiCache
        cache.lookup_and_insert(seq_b)

        # seq_a returns after tool pause -> warm pull from Host HiCache!
        g2, h2, m2 = cache.lookup_and_insert(seq_a)
        self.assertEqual((g2, h2, m2), (0, 128, 0))

        # Immediate follow-up hits GPU HBM directly
        g3, h3, m3 = cache.lookup_and_insert(seq_a)
        self.assertEqual((g3, h3, m3), (128, 0, 0))

    def test_chain_hash_prevents_non_prefix_block_collision(self) -> None:
        cache = TieredPrefixCache(
            gpu_capacity_tokens=512, hicache_capacity_tokens=512, block_size=64
        )
        shared_tail = list(range(500, 564))
        seq1 = list(range(1, 65)) + shared_tail
        seq2 = list(range(200, 264)) + shared_tail
        cache.lookup_and_insert(seq1)
        g, h, m = cache.lookup_and_insert(seq2)
        self.assertEqual((g, h, m), (0, 0, 128))

    def test_worker_queue_contention_and_active_load(self) -> None:
        w = WorkerNode(worker_id=0)
        ttft1, _, _, _ = w.execute(0.0, list(range(1, 1025)), decode_tokens=32)
        self.assertEqual(w.active_load(5.0), 1)
        ttft2, g2, _, _ = w.execute(1.0, list(range(1, 1025)), decode_tokens=32)
        self.assertEqual(g2, 1024)
        self.assertGreater(ttft1, 0.0)
        self.assertGreater(ttft2, 0.0)
        self.assertEqual(w.active_load(10_000.0), 0)


class TestRouterPoliciesAndThresholdSweep(unittest.TestCase):
    def test_workload_generation_deterministic(self) -> None:
        w1 = generate_agentic_workload(seed=2026)
        w2 = generate_agentic_workload(seed=2026)
        self.assertEqual(len(w1), len(w2))
        self.assertGreater(len(w1), 300)
        self.assertTrue(any(r.is_branch for r in w1))

    def test_dual_threshold_beats_random_and_avoids_pure_cache_avalanche(self) -> None:
        r_rand = simulate_router("random", "random")
        r_sq = simulate_router("shortest_queue", "sq")
        r_pure = simulate_router("pure_cache_aware", "pure")
        r_dual = simulate_router("dual_threshold_radix", "dual")

        # Pure cache-aware triggers severe hot-worker skew & p99 explosion
        self.assertGreater(r_pure.imbalance_ratio, 2.5)
        self.assertGreater(r_pure.ttft_p99_ms, 1000.0)

        # Dual-threshold preserves high cache hit while cutting p99 dramatically
        self.assertGreater(r_dual.total_hit_pct, r_rand.total_hit_pct + 25.0)
        self.assertGreater(r_dual.total_hit_pct, r_sq.total_hit_pct + 25.0)
        self.assertLess(r_dual.ttft_p50_ms, r_sq.ttft_p50_ms * 0.6)
        self.assertLess(r_dual.ttft_p99_ms, r_pure.ttft_p99_ms * 0.1)
        self.assertGreater(r_dual.hicache_hit_pct, 5.0)

    def test_invalid_policy_raises(self) -> None:
        with self.assertRaises(ValueError):
            simulate_router("invalid_policy", "bad")

    def test_threshold_monotonic_fallback_behavior(self) -> None:
        r_strict = simulate_router(
            "dual_threshold_radix",
            "strict",
            balance_abs_threshold=2,
            balance_rel_threshold=1.10,
        )
        r_loose = simulate_router(
            "dual_threshold_radix",
            "loose",
            balance_abs_threshold=999,
            balance_rel_threshold=99.0,
        )
        self.assertGreater(r_strict.lb_fallback_pct, 30.0)
        self.assertEqual(r_loose.lb_fallback_pct, 0.0)
        self.assertLess(r_strict.ttft_p99_ms, r_loose.ttft_p99_ms * 0.1)


class TestBranchSharingAndToolPauseModel(unittest.TestCase):
    def test_branch_sharing_single_branch_zero_savings(self) -> None:
        rep = compute_branch_sharing(1)
        self.assertAlmostEqual(rep.kv_saved_pct, 0.0, places=4)
        self.assertAlmostEqual(rep.prefill_speedup, 1.0, places=4)

    def test_branch_sharing_4_and_16_branches(self) -> None:
        r4 = compute_branch_sharing(4)
        r16 = compute_branch_sharing(16)
        self.assertGreater(r4.kv_saved_pct, 65.0)
        self.assertGreater(r4.prefill_speedup, 3.0)
        self.assertGreater(r16.kv_saved_pct, 85.0)
        self.assertGreater(r16.prefill_speedup, 8.0)

    def test_branch_sharing_invalid_branches_raises(self) -> None:
        with self.assertRaises(ValueError):
            compute_branch_sharing(0)

    def test_tool_pause_quadratic_attention_increases_breakeven(self) -> None:
        r4k = compute_tool_pause_breakeven(4096)
        r64k = compute_tool_pause_breakeven(65536)
        self.assertGreater(r64k.hicache_speedup, r4k.hicache_speedup * 1.5)
        self.assertGreater(r64k.pin_breakeven_sec, r4k.pin_breakeven_sec * 1.5)
        self.assertGreater(r4k.recompute_ms, r4k.hicache_pull_ms * 5.0)

    def test_cli_main_all_scenarios_succeed(self) -> None:
        for sc in ("router", "threshold", "branch", "hicache"):
            self.assertEqual(main(["--scenario", sc]), 0)


if __name__ == "__main__":
    unittest.main()
