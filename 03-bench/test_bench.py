"""Unit tests for 03-bench scripts (sim_stats and sim_serve)."""
import math
import os
import random
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sim_serve
import sim_stats


class TestSimStats(unittest.TestCase):
    def test_percentile_mean_std(self):
        self.assertTrue(math.isnan(sim_stats.pct([], 50)))
        self.assertTrue(math.isnan(sim_stats.mean([])))
        self.assertTrue(math.isnan(sim_stats.std([])))

        self.assertEqual(sim_stats.pct([42.0], 99), 42.0)
        xs = [40.0, 10.0, 30.0, 20.0]
        self.assertAlmostEqual(sim_stats.pct(xs, 0), 10.0)
        self.assertAlmostEqual(sim_stats.pct(xs, 25), 17.5)
        self.assertAlmostEqual(sim_stats.pct(xs, 50), 25.0)
        self.assertAlmostEqual(sim_stats.pct(xs, 75), 32.5)
        self.assertAlmostEqual(sim_stats.pct(xs, 100), 40.0)
        self.assertAlmostEqual(sim_stats.mean(xs), 25.0)
        self.assertAlmostEqual(sim_stats.std(xs), math.sqrt(125.0))

    def test_parse_slos(self):
        self.assertEqual(sim_stats.parse_slos(['TTFT:1500', 'tpot:40', 'e2el:5000']),
                         {'ttft': 1500.0, 'tpot': 40.0, 'e2el': 5000.0})
        with self.assertRaises(SystemExit):
            sim_stats.parse_slos(['itl:10'])

    def test_summarize_and_goodput_with_errors_and_single_token(self):
        det = {
            'input_lens': [100, 100, 100, 100],
            'output_lens': [4, 1, 4, 0],
            'ttfts': [0.5, 0.2, 2.5, 0.0],
            'itls': [[0.02, 0.02, 0.02], [], [0.05, 0.05, 0.05], []],
            'errors': ['', '', '', 'timeout'],
        }
        m = sim_stats.summarize(det, dur=10.0)
        # 3 requests succeed; req 1 has output_len=1 so excluded from TPOT.
        self.assertEqual(m['completed'], 3)
        self.assertEqual(m['total_input_tokens'], 300)
        self.assertEqual(m['total_output_tokens'], 9)
        self.assertAlmostEqual(m['request_throughput'], 0.3)
        self.assertAlmostEqual(m['output_throughput'], 0.9)
        # TPOT values in ms: req0 = 20ms, req2 = 50ms -> median 35ms.
        self.assertAlmostEqual(m['median_tpot_ms'], 35.0, places=6)
        self.assertAlmostEqual(m['max_itl_ms'], 50.0, places=6)

        gp = sim_stats.goodput(det, {'ttft': 1000.0, 'tpot': 30.0}, dur=10.0)
        # Req 0 (ttft 500, tpot 20) and Req 1 (ttft 200, tpot 0) pass both; req 2 fails both; req 3 failed.
        self.assertAlmostEqual(gp['slo_attainment'], 2 / 4)
        self.assertAlmostEqual(gp['request_goodput'], 2 / 10.0)
        self.assertAlmostEqual(gp['slo_attainment_by_metric']['ttft'], 2 / 4)
        self.assertAlmostEqual(gp['slo_attainment_by_metric']['tpot'], 2 / 4)

    def test_itl_spikes(self):
        det = {
            'input_lens': [10],
            'output_lens': [6],
            'ttfts': [0.1],
            'itls': [[0.01, 0.01, 0.01, 0.01, 0.10]],
            'errors': [''],
        }
        sp = sim_stats.itl_spikes(det, k=3.0)
        self.assertAlmostEqual(sp['median_ms'], 10.0)
        self.assertAlmostEqual(sp['frac'], 0.2)
        self.assertAlmostEqual(sp['time_frac'], 0.10 / 0.14)
        self.assertAlmostEqual(sp['max_ms'], 100.0)

        empty_det = {'input_lens': [10], 'output_lens': [1], 'ttfts': [0.1], 'itls': [[]], 'errors': ['']}
        self.assertIsNone(sim_stats.itl_spikes(empty_det))

    def test_steady_window_detection(self):
        # Missing start_times returns None.
        self.assertIsNone(sim_stats.steady_window({'output_lens': [2], 'input_lens': [2],
                                                   'ttfts': [0.1], 'itls': [[0.1]]}))

        # 4 requests all active on [2.0, 6.0]: peak concurrency = 4.
        det = {
            'start_times': [0.0, 1.0, 2.0, 2.0],
            'input_lens': [10] * 4,
            'output_lens': [3] * 4,
            'ttfts': [3.0, 2.0, 1.0, 1.0],
            'itls': [[1.0, 2.0], [1.0, 2.0], [1.0, 2.0], [1.0, 2.0]],
            'e2els': [6.0, 5.0, 4.0, 4.0],
            'errors': [''] * 4,
        }
        w = sim_stats.steady_window(det, ratio=0.8)
        self.assertEqual(w['peak'], 4)
        self.assertEqual(w['threshold'], 4)
        self.assertAlmostEqual(w['start'], 2.0)
        self.assertAlmostEqual(w['end'], 6.0)
        self.assertAlmostEqual(w['dur'], 4.0)
        self.assertEqual(w['n_start'], 2)
        # All 4 requests emit 3 tokens inside [2.0, 6.0] (at t=3,4,6; t=3,4,6; t=3,4,6; t=3,4,6).
        self.assertAlmostEqual(w['output_throughput'], 12 / 4.0)

    def test_knee_identifies_slo_limit_and_saturation(self):
        def make_run(rate, out_tps, att):
            return sim_stats.Run({
                'request_rate': rate,
                'duration': 10.0,
                'output_throughput': out_tps,
                'slo_attainment': att,
                'request_goodput': rate * att,
            })

        rows = [
            make_run(2, 500, 1.0),
            make_run(4, 1000, 0.995),
            make_run(6, 1020, 0.80),
        ]
        best, flat = sim_stats.knee(rows, {'ttft': 2000}, target=0.99)
        self.assertEqual(best.rate, 4)
        self.assertEqual(flat.rate, 4)


class TestSimServe(unittest.TestCase):
    def test_random_lens_bounds_and_fixed_ratio(self):
        rng = random.Random(0)
        fixed = sim_serve.random_lens(512, 1.0, 20, rng)
        self.assertEqual(fixed, [512] * 20)
        varied = sim_serve.random_lens(100, 0.5, 50, rng)
        self.assertTrue(all(50 <= x <= 100 for x in varied))
        self.assertGreater(len(set(varied)), 1)

    def test_request_completion_and_single_token_edge(self):
        srv = sim_serve.Server('qwen3-8b', 'h100-sxm', chunk=4096)
        steps = []
        reqs = sim_serve.simulate(srv, n=12, inp=256, out=8, rate=10.0, seed=1, steps=steps)
        self.assertEqual(len(reqs), 12)
        for r in reqs:
            self.assertIsNotNone(r.end)
            self.assertEqual(r.gen, 8)
            self.assertEqual(len(r.itl), 7)
            self.assertGreater(r.ttft, 0.0)
            self.assertGreater(r.end, r.send)
        self.assertTrue(any(s[0] == 'prefill' for s in steps))
        self.assertTrue(any(s[0] == 'decode' for s in steps))

        # Single output token finishes right after prefill with no decode ITLs.
        reqs1 = sim_serve.simulate(srv, n=4, inp=128, out=1, rate=math.inf, seed=2)
        for r in reqs1:
            self.assertEqual(r.gen, 1)
            self.assertEqual(r.itl, [])
            self.assertAlmostEqual(r.end - r.send, r.ttft, places=9)

    def test_higher_arrival_rate_increases_latency(self):
        srv = sim_serve.Server('qwen3-8b', 'h100-sxm', chunk=4096)
        low_reqs = sim_serve.simulate(srv, n=40, inp=1024, out=64, rate=2.0, seed=7)
        high_reqs = sim_serve.simulate(srv, n=40, inp=1024, out=64, rate=40.0, seed=7)
        low_res = sim_serve.to_result(low_reqs, 2.0, None, {})
        high_res = sim_serve.to_result(high_reqs, 40.0, None, {})
        self.assertGreater(high_res['median_ttft_ms'], low_res['median_ttft_ms'])
        self.assertGreater(high_res['p99_ttft_ms'], low_res['p99_ttft_ms'])
        self.assertGreater(high_res['median_e2e_latency_ms'], low_res['median_e2e_latency_ms'])

    def test_max_concurrency_and_mixed_chunk(self):
        srv_def = sim_serve.Server('qwen3-8b', 'h100-sxm', chunk=2048, mixed=False)
        srv_mix = sim_serve.Server('qwen3-8b', 'h100-sxm', chunk=2048, mixed=True)
        reqs_def = sim_serve.simulate(srv_def, n=24, inp=1024, out=64, rate=15.0, seed=3)
        reqs_mix = sim_serve.simulate(srv_mix, n=24, inp=1024, out=64, rate=15.0, seed=3)
        res_def = sim_serve.to_result(reqs_def, 15.0, None, {})
        res_mix = sim_serve.to_result(reqs_mix, 15.0, None, {})
        self.assertLessEqual(res_mix['max_itl_ms'], res_def['max_itl_ms'])

        reqs_conc = sim_serve.simulate(srv_def, n=16, inp=256, out=16, rate=math.inf, max_conc=4, seed=3)
        self.assertTrue(all(r.send >= r.arr for r in reqs_conc))
        # At least some requests had to wait on the client semaphore when rate=inf and max_conc=4.
        self.assertTrue(any(r.send > 0.0 for r in reqs_conc))

    def test_cli_serve_and_stats_pipeline(self):
        with tempfile.TemporaryDirectory() as td:
            out_path = os.path.join(td, 'sim.jsonl')
            res1 = subprocess.run(
                [sys.executable, os.path.join(HERE, 'sim_serve.py'),
                 '--num-prompts', '15', '--random-input-len', '256',
                 '--random-output-len', '32', '--request-rate', '10',
                 '--output-file', out_path],
                capture_output=True, text=True, check=True,
            )
            self.assertIn('已写入', res1.stdout)
            res2 = subprocess.run(
                [sys.executable, os.path.join(HERE, 'sim_stats.py'),
                 out_path, '--detail', 'all', '--steady', '0.8'],
                capture_output=True, text=True, check=True,
            )
            self.assertIn('ITL 尖峰', res2.stdout)
            self.assertIn('稳态窗口', res2.stdout)


if __name__ == '__main__':
    unittest.main()
