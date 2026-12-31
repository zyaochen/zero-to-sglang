#!/usr/bin/env python3
"""Unit tests for SGL-29 simulator (sim_alignment_bench.py)."""

import unittest

from sim_alignment_bench import (
    KernelEvent,
    RequestRecord,
    SweepPoint,
    analyze_trace_events,
    binary_search_first_divergent_layer,
    compute_alignment_metrics,
    decompose_quantization_error,
    demo_fp_non_associativity,
    kv_bytes_per_token,
    linear_percentile,
    merge_intervals_us,
    moe_padding_fusion_ledger,
    pareto_frontier,
    simulate_greedy_margin_flip,
    summarize_requests,
)


class TestSGL29AlignmentBench(unittest.TestCase):
    def test_fp_non_associativity(self) -> None:
        res = demo_fp_non_associativity()
        self.assertFalse(res["exact_equal"])
        self.assertEqual(res["left_assoc"], 1.0)
        self.assertEqual(res["right_assoc"], 0.0)
        self.assertGreater(res["reduction_drift"], 0.0)

    def test_greedy_margin_flip(self) -> None:
        safe = simulate_greedy_margin_flip(margin=0.5, perturbation=0.002)
        self.assertFalse(safe.top1_flipped)
        flipped = simulate_greedy_margin_flip(margin=0.001, perturbation=0.0015)
        self.assertTrue(flipped.top1_flipped)
        self.assertEqual(flipped.ref_top1, 0)
        self.assertEqual(flipped.test_top1, 1)

    def test_alignment_metrics_identical_and_divergent(self) -> None:
        ref = [8.0, 6.0, 4.0, 2.0]
        exact = compute_alignment_metrics(ref, ref)
        self.assertAlmostEqual(exact.max_abs_err, 0.0, places=12)
        self.assertAlmostEqual(exact.rel_l2, 0.0, places=12)
        self.assertAlmostEqual(exact.cosine_sim, 1.0, places=12)
        self.assertAlmostEqual(exact.kl_div, 0.0, places=12)
        self.assertTrue(exact.top1_match)
        self.assertTrue(exact.allclose)

        bad = [5.5, 8.2, 4.0, 2.0]
        m = compute_alignment_metrics(ref, bad, atol=1e-2, rtol=1e-2)
        self.assertFalse(m.top1_match)
        self.assertFalse(m.allclose)
        self.assertGreater(m.kl_div, 0.5)

    def test_binary_search_layer_localization(self) -> None:
        errs = [0.001] * 19 + [0.03] * 13
        idx, probes = binary_search_first_divergent_layer(errs, threshold=0.01)
        self.assertEqual(idx, 19)
        self.assertLessEqual(probes, 6)

        all_good, _ = binary_search_first_divergent_layer([0.001] * 32, threshold=0.01)
        self.assertIsNone(all_good)

    def test_quantization_error_decomposition(self) -> None:
        fp = [10.0, 9.0, 5.0, 1.0]
        qref = [9.98, 9.01, 5.02, 0.99]
        buggy = [8.50, 9.60, 5.10, 1.40]
        split = decompose_quantization_error(fp, qref, buggy)
        self.assertLess(split["scheme_rel_l2"], 0.005)
        self.assertGreater(split["impl_rel_l2"], 0.08)

    def test_kv_bytes_per_token(self) -> None:
        # 32 layers, 8 KV heads, 128 head_dim, BF16 (2 bytes) = 131072 B = 128 KiB
        b = kv_bytes_per_token(32, 8, 128, 2)
        self.assertEqual(b, 128 * 1024)
        self.assertAlmostEqual(b * 32768 / (1024**3), 4.0, places=6)

    def test_linear_percentile_and_goodput_filter(self) -> None:
        self.assertAlmostEqual(linear_percentile([10.0, 20.0, 30.0, 40.0], 50.0), 25.0)
        self.assertAlmostEqual(linear_percentile([10.0, 20.0, 30.0, 40.0], 90.0), 37.0)

        recs = [
            RequestRecord(1, "warmup", None, False, 999.0, 99.0, 100, 0.0, 2.0),
            RequestRecord(2, "profiling", "oom", False, 100.0, 10.0, 0, 5.0, 6.0),
            RequestRecord(3, "profiling", None, True, 100.0, 10.0, 10, 5.0, 6.0),
            RequestRecord(4, "profiling", None, False, 120.0, 15.0, 200, 10.0, 14.0),
            RequestRecord(5, "profiling", None, False, 600.0, 20.0, 200, 12.0, 20.0),
        ]
        s = summarize_requests(recs, ttft_slo_ms=500.0, tpot_slo_ms=30.0)
        self.assertEqual(s.valid_records, 2)
        self.assertEqual(s.good_records, 1)
        self.assertAlmostEqual(s.good_request_fraction, 0.5)
        self.assertAlmostEqual(s.goodput_req_s, 0.1)

    def test_pareto_frontier_drops_dominated(self) -> None:
        pts = [
            SweepPoint(8, 700.0, 20.0, 1.0),
            SweepPoint(32, 2200.0, 38.0, 0.95),
            SweepPoint(48, 2050.0, 55.0, 0.60),  # Dominated by 32
            SweepPoint(64, 2260.0, 75.0, 0.30),
        ]
        pf = pareto_frontier(pts)
        self.assertEqual([p.concurrency for p in pf], [8, 32, 64])

    def test_interval_union_never_exceeds_span(self) -> None:
        events = [
            KernelEvent("a", 0, 0.0, 50.0),
            KernelEvent("b", 1, 10.0, 60.0),
            KernelEvent("c", 0, 70.0, 100.0),
        ]
        self.assertAlmostEqual(merge_intervals_us([(0, 50), (10, 60), (70, 100)]), 90.0)
        tr = analyze_trace_events(events)
        self.assertGreater(tr["raw_sum_us"], tr["span_us"])
        self.assertLessEqual(tr["union_us"], tr["span_us"])
        self.assertAlmostEqual(tr["union_us"], 90.0)

    def test_moe_padding_fusion_ledger(self) -> None:
        m = moe_padding_fusion_ledger()
        self.assertAlmostEqual(m["saved_per_call_us"], 1.31, places=2)
        self.assertAlmostEqual(m["kernel_reduction_pct"], 16.71, places=1)
        self.assertGreater(m["e2e_gain_pct"], 1.0)


if __name__ == "__main__":
    unittest.main()
