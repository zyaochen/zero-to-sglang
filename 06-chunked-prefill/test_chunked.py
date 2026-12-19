"""Unit tests for 06-chunked-prefill/sim_chunked.py."""
import os
import subprocess
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sim_chunked


class TestMemoryAccounting(unittest.TestCase):
    def test_reserved_mb_and_kv_tokens_monotonicity(self):
        # Larger chunk reserves more activation + graph memory, reducing KV tokens on L40S (no 10G floor).
        k2 = sim_chunked.kv_tokens('qwen3-8b', 'l40s', 2048)
        k8 = sim_chunked.kv_tokens('qwen3-8b', 'l40s', 8192)
        k16 = sim_chunked.kv_tokens('qwen3-8b', 'l40s', 16384)
        self.assertLess(k2['reserved'], k8['reserved'])
        self.assertLess(k8['reserved'], k16['reserved'])
        self.assertGreater(k2['tokens'], k8['tokens'])
        self.assertGreater(k8['tokens'], k16['tokens'])

        # Disabled chunk (-1) uses MAX_PREFILL_TOKENS for activation and 0 prefill graphs.
        r_off, act_off, graph_off, _ = sim_chunked.reserved_mb(46068, -1)
        self.assertEqual(act_off, sim_chunked.MAX_PREFILL_TOKENS)
        self.assertEqual(graph_off, 32 * 2)  # decode max_bs=32 on L40S, 0 prefill graphs
        self.assertGreater(r_off, 0)

        # H100 triggers 10 GiB floor at chunk=2048, not at chunk=8192.
        h2 = sim_chunked.kv_tokens('qwen3-8b', 'h100-sxm', 2048)
        h8 = sim_chunked.kv_tokens('qwen3-8b', 'h100-sxm', 8192)
        self.assertTrue(h2['floor'])
        self.assertFalse(h8['floor'])


class TestAdderAndChunkedBehavior(unittest.TestCase):
    def test_adder_truncation_and_continuation(self):
        r = sim_chunked.Req(0, 'long', inp=5000, max_new=32, arr=0.0)
        ad = sim_chunked.Adder(free=10_000, running=[], chunk=2048, num_mixed=0)
        state = ad.add_one_req(r)
        self.assertEqual(state, sim_chunked.OTHER)
        self.assertIs(ad.new_chunked, r)
        self.assertEqual(r.extend_len, 2048)
        r.prefix_len = r.extend_end

        # Continue chunk 2 (2048 -> 4096) and chunk 3 (4096 -> 5000).
        ad2 = sim_chunked.Adder(free=7952, running=[], chunk=2048, num_mixed=0)
        rem2 = ad2.add_chunked_req(r)
        self.assertIs(rem2, r)
        self.assertEqual(r.extend_end, 4096)
        r.prefix_len = r.extend_end

        ad3 = sim_chunked.Adder(free=5904, running=[], chunk=2048, num_mixed=0)
        rem3 = ad3.add_chunked_req(r)
        self.assertIsNone(rem3)
        self.assertEqual(r.extend_end, 5000)

    def test_adder_no_token_and_non_chunked_other(self):
        r1 = sim_chunked.Req(0, 'short', inp=100, max_new=50, arr=0.0)
        ad_tight = sim_chunked.Adder(free=120, running=[], chunk=2048, num_mixed=0)
        self.assertEqual(ad_tight.add_one_req(r1), sim_chunked.NO_TOKEN)

        # Non-chunked (chunk=None): first req may exceed rem_input, second must return OTHER.
        r_big1 = sim_chunked.Req(0, 'long', inp=20_000, max_new=10, arr=0.0)
        r_big2 = sim_chunked.Req(1, 'long', inp=100, max_new=10, arr=0.0)
        ad_off = sim_chunked.Adder(free=100_000, running=[], chunk=None, num_mixed=0)
        self.assertEqual(ad_off.add_one_req(r_big1), sim_chunked.OTHER)
        self.assertEqual(ad_off.add_one_req(r_big2), sim_chunked.OTHER)

    def _run_wl(self, chunk, mixed=False, interval=0, min_bs=0):
        sim, _ = sim_chunked.build('qwen3-8b', 'h100-sxm', chunk, mixed, interval, min_bs)
        reqs = sim_chunked.wl_one(
            n_short=16, short_in=512, short_out=128, long_in=16384, long_out=32, long_at=0.5,
        )
        sim.run(reqs)
        t1 = max(r.end for r in reqs if r.kind == 'short')
        return sim, reqs, sim_chunked.metrics(reqs, sim, (0.5, t1))

    def test_token_conservation_across_all_modes(self):
        configs = [
            (-1, False, 0),
            (2048, False, 0),
            (4096, False, 0),
            (2048, True, 0),
            (4096, True, 0),
            (4096, False, 4),
        ]
        for chunk, mixed, interval in configs:
            sim, reqs, _ = self._run_wl(chunk, mixed=mixed, interval=interval)
            self.assertEqual(sim.free, sim.cap, (chunk, mixed, interval))
            self.assertIsNone(sim.chunked)
            self.assertEqual(sim.running, [])
            self.assertEqual(sim.waiting, [])
            for r in reqs:
                self.assertEqual(r.kv, 0)
                self.assertEqual(r.prefix_len, r.inp)
                self.assertEqual(r.gen, r.max_new)
                self.assertEqual(len(r.itl), r.max_new - 1)
                self.assertIsNotNone(r.ttft)
                self.assertGreater(r.ttft, 0.0)
                self.assertIsNotNone(r.end)

    def test_chunk_count_and_mixed_vs_non_chunked_itl_ttft(self):
        _, reqs_off, m_off = self._run_wl(chunk=-1, mixed=False)
        _, reqs_def, m_def = self._run_wl(chunk=2048, mixed=False)
        _, reqs_mix_2k, m_mix_2k = self._run_wl(chunk=2048, mixed=True)
        _, _reqs_mix_8k, m_mix_8k = self._run_wl(chunk=8192, mixed=True)

        long_off = next(r for r in reqs_off if r.kind == 'long')
        long_def = next(r for r in reqs_def if r.kind == 'long')
        long_mix = next(r for r in reqs_mix_2k if r.kind == 'long')

        self.assertEqual(long_off.chunks, 1)
        self.assertEqual(long_def.chunks, 16384 // 2048)
        self.assertGreaterEqual(long_mix.chunks, 16384 // 2048)

        # Mixed chunked prefill rides decode tokens on each chunk, drastically cutting ITL max.
        self.assertLess(m_mix_2k['itl_max'], m_off['itl_max'] * 0.4)
        self.assertLess(m_mix_2k['itl_max'], m_def['itl_max'] * 0.4)
        # Smaller mixed chunk produces smaller max ITL than larger mixed chunk.
        self.assertLess(m_mix_2k['itl_max'], m_mix_8k['itl_max'])
        # Mixed mode slightly extends long prompt TTFT because decode work is piggybacked.
        self.assertGreater(m_mix_2k['long_ttft'], m_off['long_ttft'])

    def test_prefill_decode_interval_and_min_bs_bypass(self):
        sim_0, _, m_0 = self._run_wl(chunk=4096, mixed=False, interval=0)
        sim_i, _, m_i = self._run_wl(chunk=4096, mixed=False, interval=4, min_bs=0)
        sim_hi, _, m_hi = self._run_wl(chunk=4096, mixed=False, interval=4, min_bs=32)

        self.assertEqual(sim_0.st['deferred'], 0)
        self.assertGreater(sim_i.st['deferred'], 0)
        # Interval interleaves decode steps between chunks -> lower ITL max, higher long TTFT.
        self.assertLess(m_i['itl_max'], m_0['itl_max'])
        self.assertGreater(m_i['long_ttft'], m_0['long_ttft'])
        # min_bs=32 > 16 running reqs clears interval deferral completely.
        self.assertEqual(sim_hi.st['deferred'], 0)
        self.assertAlmostEqual(m_hi['long_ttft'], m_0['long_ttft'], places=6)

    def test_cli_memory_and_trace_scenarios(self):
        res_mem = subprocess.run(
            [sys.executable, os.path.join(HERE, 'sim_chunked.py'),
             '--scenario', 'memory', '--gpus', 'l40s', 'h100-sxm'],
            capture_output=True, text=True, check=True,
        )
        self.assertIn('KV tokens', res_mem.stdout)

        res_tr = subprocess.run(
            [sys.executable, os.path.join(HERE, 'sim_chunked.py'),
             '--scenario', 'trace', '--n-short', '8', '--log-head', '5', '--enable-mixed-chunk'],
            capture_output=True, text=True, check=True,
        )
        self.assertIn('[MIXED', res_tr.stdout)


if __name__ == '__main__':
    unittest.main()
