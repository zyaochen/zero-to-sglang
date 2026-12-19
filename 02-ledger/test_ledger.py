"""Unit tests for 02-ledger scripts (sim_ledger and sim_roofline)."""
import io
import os
import subprocess
import sys
import unittest
from contextlib import redirect_stdout

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..'))
import sim_ledger
import sim_roofline
from common.specs import GPUS, MODELS


class TestSimLedger(unittest.TestCase):
    def test_memory_conservation_all_cases(self):
        for name, mk, gk, tp, wd, kd, ratio in sim_ledger.CASES:
            L = sim_ledger.ledger(mk, gk, tp, wd, kd, swa_ratio=ratio)
            cuda_ctx = L['total'] - L['pre']
            reconstructed = cuda_ctx + L['w'] + L['slack'] + L['rest']
            self.assertAlmostEqual(reconstructed, L['total'], places=9, msg=name)
            self.assertGreater(L['tokens'], 0, msg=name)
            self.assertEqual(L['tokens'], int(L['rest'] * sim_ledger.GiB // L['cell']), msg=name)
            expected_r2t = (L['running'] + 1) * (L['model'].context + 4) * 4 / sim_ledger.GiB
            self.assertAlmostEqual(L['r2t'], expected_r2t, places=9, msg=name)

    def test_kv_capacity_monotonicity(self):
        # Increasing mem_frac increases KV token capacity.
        t_low = sim_ledger.ledger('qwen3-8b', 'h100-sxm', mem_frac=0.70)['tokens']
        t_mid = sim_ledger.ledger('qwen3-8b', 'h100-sxm', mem_frac=0.80)['tokens']
        t_hi = sim_ledger.ledger('qwen3-8b', 'h100-sxm', mem_frac=0.90)['tokens']
        self.assertLess(t_low, t_mid)
        self.assertLess(t_mid, t_hi)

        # Higher TP reduces per-GPU weights and increases KV capacity for GQA 70B.
        l4 = sim_ledger.ledger('llama3.1-70b', 'h100-sxm', tp=4)
        l8 = sim_ledger.ledger('llama3.1-70b', 'h100-sxm', tp=8)
        self.assertAlmostEqual(l4['w'], l8['w'] * 2, places=6)
        self.assertGreater(l8['tokens'], l4['tokens'])

        # FP8 KV halves per-token cell size and roughly doubles tokens.
        bf16 = sim_ledger.ledger('qwen3-8b', 'h100-sxm', kv_dtype='bf16')
        fp8 = sim_ledger.ledger('qwen3-8b', 'h100-sxm', kv_dtype='fp8')
        self.assertEqual(bf16['cell'], fp8['cell'] * 2)
        self.assertGreaterEqual(fp8['tokens'], bf16['tokens'] * 2)

    def test_swa_and_mla_cell_bytes(self):
        # SWA: lowering swa_ratio shrinks cell cost and increases full-attention token pool.
        swa_hi = sim_ledger.ledger('gpt-oss-120b', 'h100-sxm', swa_ratio=0.8)
        swa_lo = sim_ledger.ledger('gpt-oss-120b', 'h100-sxm', swa_ratio=0.25)
        self.assertLess(swa_lo['cell'], swa_hi['cell'])
        self.assertGreater(swa_lo['tokens'], swa_hi['tokens'])
        self.assertGreater(swa_hi['swa_need'], 0)
        self.assertEqual(swa_hi['swa_tokens'], int(swa_hi['tokens'] * 0.8))

        # MLA: per-token KV is invariant to TP because every rank stores full latent.
        c4, f4, s4, h4 = sim_ledger.cell_bytes(MODELS['deepseek-v3'], 4, 'bf16', 0.8)
        c8, f8, s8, h8 = sim_ledger.cell_bytes(MODELS['deepseek-v3'], 8, 'bf16', 0.8)
        self.assertEqual((c4, f4, s4, h4), (c8, f8, s8, h8))
        self.assertEqual((s4, h4), (0, 0))
        self.assertEqual(c4, 61 * (512 + 64) * 2)

    def test_negative_kv_budget_yields_zero_tokens(self):
        L = sim_ledger.ledger('qwen3-8b', 'rtx4090', mem_frac=0.6)
        self.assertLess(L['rest'], 0)
        self.assertEqual(L['tokens'], 0)

    def test_reserved_mb_floor_and_mla_graph(self):
        # On >60 GiB GPU with small chunk, 10 GiB floor applies.
        r_small = sim_ledger.reserved_mb(MODELS['qwen3-8b'], 81559, 1, 2048, 32)
        self.assertEqual(r_small, 10 * 1024)
        # On RTX 4090 (<60 GiB), no 10 GiB floor.
        r_4090 = sim_ledger.reserved_mb(MODELS['qwen3-8b'], 24564, 1, 2048, 32)
        self.assertLess(r_4090, 10 * 1024)
        # MLA reserves more graph memory than non-MLA for the same small chunk.
        r_mla = sim_ledger.reserved_mb(MODELS['deepseek-v3'], 24564, 1, 2048, 32)
        self.assertGreater(r_mla, r_4090)

    def test_cli_compare_and_single(self):
        res = subprocess.run(
            [sys.executable, os.path.join(HERE, 'sim_ledger.py'), '--compare'],
            capture_output=True, text=True, check=True,
        )
        self.assertIn('Qwen3-8B', res.stdout)
        self.assertIn('DeepSeek-V3', res.stdout)

        res2 = subprocess.run(
            [sys.executable, os.path.join(HERE, 'sim_ledger.py'),
             '--model', 'gpt-oss-120b', '--gpu', 'h100-sxm', '--swa-ratio', '0.25'],
            capture_output=True, text=True, check=True,
        )
        self.assertIn('swa_layer_tokens', res2.stdout)


class TestSimRoofline(unittest.TestCase):
    def test_experts_hit_properties(self):
        self.assertEqual(sim_roofline.experts_hit(128, 8, 0), 0.0)
        self.assertAlmostEqual(sim_roofline.experts_hit(128, 8, 1), 8.0, places=9)
        vals = [sim_roofline.experts_hit(128, 8, b) for b in (1, 4, 16, 64, 512)]
        self.assertEqual(vals, sorted(vals))
        self.assertLessEqual(vals[-1], 128.0)

    def test_peak_tflops_fallback(self):
        self.assertEqual(sim_roofline.peak_tflops(GPUS['h100-sxm'], 'fp8'), GPUS['h100-sxm'].fp8_tflops)
        self.assertEqual(sim_roofline.peak_tflops(GPUS['h100-sxm'], 'bf16'), GPUS['h100-sxm'].bf16_tflops)
        # A100 has no FP8 Tensor Core, so falls back to BF16 peak.
        self.assertEqual(sim_roofline.peak_tflops(GPUS['a100-80g'], 'fp8'), GPUS['a100-80g'].bf16_tflops)

    def test_roofline_ai_and_regime_transitions(self):
        step = sim_roofline.Step('qwen3-8b', 'h100-sxm', tp=1)
        ridge = step.peak / step.bw

        d1 = step.decode(1, 1024)
        self.assertAlmostEqual(d1['ai'], d1['flops'] / d1['bytes'], places=9)
        self.assertAlmostEqual(d1['t'], max(d1['t_c'], d1['t_m']), places=12)
        self.assertEqual(d1['bound'], '带宽')
        self.assertLess(d1['ai'], ridge)

        p4096 = step.prefill(4096)
        self.assertAlmostEqual(p4096['ai'], p4096['flops'] / p4096['bytes'], places=9)
        self.assertEqual(p4096['bound'], '算力')
        self.assertGreater(p4096['ai'], ridge)

        # Arithmetic intensity increases monotonically with batch size and chunk size.
        decode_ais = [step.decode(bs, 1024)['ai'] for bs in (1, 8, 32, 128)]
        self.assertEqual(decode_ais, sorted(decode_ais))
        prefill_ais = [step.prefill(n)['ai'] for n in (16, 128, 1024, 4096)]
        self.assertEqual(prefill_ais, sorted(prefill_ais))

    def test_swa_kv_read_caps_window(self):
        step = sim_roofline.Step('gpt-oss-120b', 'h100-sxm', tp=1)
        m = step.m
        r_win = step.kv_read(m.window)
        r_4win = step.kv_read(m.window * 4)
        # Only full_layers grow beyond the sliding window.
        expected_delta = step.kv_per_layer_token() * m.full_layers * (m.window * 3)
        self.assertAlmostEqual(r_4win - r_win, expected_delta, places=6)

    def test_moe_and_mla_steps(self):
        moe = sim_roofline.Step('qwen3-235b-a22b', 'h100-sxm', tp=8, weight_dtype='fp8')
        d1 = moe.decode(1, 2048)
        d64 = moe.decode(64, 2048)
        self.assertGreater(d64['hit'], d1['hit'])
        self.assertLessEqual(d64['hit'], moe.m.experts)

        mla = sim_roofline.Step('deepseek-v3', 'h200', tp=8)
        self.assertEqual(mla.kv_per_layer_token(), (512 + 64) * 2)
        self.assertGreater(mla.prefill(2048)['flops'], 0)

    def test_mbu_from_jsonl_fixture_and_cli(self):
        step = sim_roofline.Step('qwen3-8b', 'h100-sxm', tp=1)
        fixture = os.path.join(HERE, 'sample_one_batch.jsonl')
        buf = io.StringIO()
        with redirect_stdout(buf):
            sim_roofline.mbu_from_jsonl(step, fixture)
        out = buf.getvalue()
        self.assertIn('MBU', out)
        self.assertIn('MFU', out)
        self.assertEqual(len(out.strip().splitlines()), 5)

        res = subprocess.run(
            [sys.executable, os.path.join(HERE, 'sim_roofline.py'),
             '--model', 'qwen3-8b', '--gpu', 'h100-sxm'],
            capture_output=True, text=True, check=True,
        )
        self.assertIn('拐点', res.stdout)
        self.assertIn('转为算力瓶颈', res.stdout)


if __name__ == '__main__':
    unittest.main()
