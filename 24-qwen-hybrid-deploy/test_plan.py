"""SGL-24 plan.py 的 17 个单元测试：python3 -m unittest test_plan -v"""
import io
import os
import sys
import unittest
from contextlib import redirect_stdout

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import plan  # noqa: E402


class TestConfigAnchors(unittest.TestCase):
    def test_01_qwen38_layer_split(self):
        m = plan.MODELS['qwen3.8-27b']
        self.assertEqual((m.num_layers, m.gdn_layers, m.full_attn_layers), (64, 48, 16))

    def test_02_qwen35_layer_split(self):
        m = plan.MODELS['qwen3.5-35b-a3b']
        self.assertEqual((m.num_layers, m.gdn_layers, m.full_attn_layers), (40, 30, 10))

    def test_03_qwen38_conv_dim_and_state_fp32(self):
        m = plan.MODELS['qwen3.8-27b']
        self.assertEqual(m.gdn_conv_dim, 10240)
        self.assertAlmostEqual(plan.state_bytes_per_slot(m, 'float32') / 1e6, 153.9, places=1)

    def test_04_qwen38_state_bf16(self):
        m = plan.MODELS['qwen3.8-27b']
        self.assertAlmostEqual(plan.state_bytes_per_slot(m, 'bfloat16') / 1e6, 78.4, places=1)

    def test_05_qwen35_conv_dim_and_state_fp32(self):
        m = plan.MODELS['qwen3.5-35b-a3b']
        self.assertEqual(m.gdn_conv_dim, 8192)
        # 30 * (32 * 128 * 128 * 4 + 3 * 8192 * 2) = 64,389,120 B (~64.4 MB)
        self.assertEqual(plan.state_bytes_per_slot(m, 'float32'), 64_389_120)

    def test_06_kv_bytes_per_token(self):
        m38 = plan.MODELS['qwen3.8-27b']
        m35 = plan.MODELS['qwen3.5-35b-a3b']
        self.assertEqual(plan.kv_bytes_per_token(m38, 'fp8'), 32 * 1024)
        self.assertEqual(plan.kv_bytes_per_token(m38, 'bf16'), 64 * 1024)
        self.assertEqual(plan.kv_bytes_per_token(m35, 'fp8'), 10 * 1024)


class TestTPAndEP(unittest.TestCase):
    def test_07_qwen38_safe_tp_set(self):
        m = plan.MODELS['qwen3.8-27b']
        self.assertEqual(plan.safe_tp_set(m), [1, 2, 4, 8])

    def test_08_qwen38_tp8_replicates_kv_heads(self):
        m = plan.MODELS['qwen3.8-27b']
        rows = {r['tp']: r for r in plan.tp_head_check(m)}
        self.assertEqual(rows[4]['kv_mode'], 'split')
        self.assertEqual(rows[4]['kv_per_rank'], 1)
        self.assertEqual(rows[8]['kv_mode'], 'replicate')
        self.assertEqual(rows[8]['kv_per_rank'], 1)
        self.assertFalse(rows[16]['safe'])

    def test_09_qwen35_safe_tp_set_and_replicate(self):
        m = plan.MODELS['qwen3.5-35b-a3b']
        self.assertEqual(plan.safe_tp_set(m), [1, 2, 4, 8, 16])
        rows = {r['tp']: r for r in plan.tp_head_check(m)}
        self.assertEqual(rows[2]['kv_mode'], 'split')
        self.assertEqual(rows[4]['kv_mode'], 'replicate')

    def test_10_ep_even_distribution(self):
        m = plan.MODELS['qwen3.5-35b-a3b']
        ep = plan.ep_expert_distribution(m, 8)
        self.assertTrue(ep['is_moe'])
        self.assertTrue(ep['even'])
        self.assertEqual(ep['per_rank'], [32] * 8)

    def test_11_ep_remainder_distribution(self):
        m = plan.MODELS['qwen3.5-35b-a3b']
        ep = plan.ep_expert_distribution(m, 6)
        self.assertFalse(ep['even'])
        self.assertEqual(ep['remainder'], 4)
        self.assertEqual(sum(ep['per_rank']), 256)
        self.assertEqual(ep['per_rank'], [43, 43, 43, 43, 42, 42])


class TestDualPoolCapacity(unittest.TestCase):
    def test_12_balance_ratios_match_book_table(self):
        m = plan.MODELS['qwen3.8-27b']
        self.assertAlmostEqual(plan.balance_ratio(m, 9216, 'extra_buffer', 'none', 'float32', 'fp8'), 2.55, places=2)
        self.assertAlmostEqual(plan.balance_ratio(m, 9216, 'extra_buffer', 'eagle', 'float32', 'fp8'), 4.59, places=2)
        self.assertAlmostEqual(plan.balance_ratio(m, 9216, 'extra_buffer', 'dspark', 'float32', 'fp8'), 6.63, places=2)
        self.assertAlmostEqual(plan.balance_ratio(m, 9216, 'extra_buffer', 'none', 'bfloat16', 'fp8'), 1.30, places=2)

    def test_13_replay_ring_zeros_spec_slots(self):
        m = plan.MODELS['qwen3.8-27b']
        r_no_spec = plan.balance_ratio(m, 9216, 'extra_buffer', 'none')
        r_ring = plan.balance_ratio(m, 9216, 'extra_buffer', 'eagle', replay_ring=True)
        self.assertAlmostEqual(r_no_spec, r_ring, places=6)

    def test_14_h200_fp8_eagle_matches_book_33_vs_57(self):
        m = plan.MODELS['qwen3.8-27b']
        rest = plan.pool_budget_bytes(m, plan.GPUS['h200'], 'fp8', tp=1, mem_frac=0.85, spec='eagle')
        self.assertAlmostEqual(rest / plan.GIB, 89.9, places=1)
        c_def = plan.dual_pool_capacity(m, rest, 0.90, 'extra_buffer', 'eagle')
        r_bal = plan.balance_ratio(m, 9216, 'extra_buffer', 'eagle')
        c_bal = plan.dual_pool_capacity(m, rest, r_bal, 'extra_buffer', 'eagle')
        self.assertEqual(c_def['max_reqs'], 33)
        self.assertEqual(c_def['max_kv_tokens'], 1_550_912)
        self.assertEqual(c_bal['max_reqs'], 57)
        self.assertEqual(c_bal['max_kv_tokens'], 527_342)

    def test_15_balance_ratio_equalizes_two_pools(self):
        m = plan.MODELS['qwen3.8-27b']
        rest = plan.pool_budget_bytes(m, plan.GPUS['h200'], 'fp8', tp=1, mem_frac=0.85, spec='none')
        r_bal = plan.balance_ratio(m, 9216, 'extra_buffer', 'none')
        c = plan.dual_pool_capacity(m, rest, r_bal, 'extra_buffer', 'none')
        self.assertAlmostEqual(c['max_kv_tokens'] / 9216, c['max_reqs'], delta=1.5)

    def test_16_missing_weights_refuses_fabricated_capacity(self):
        m = plan.MODELS['qwen3.5-35b-a3b']
        for prec in ('bf16', 'fp8', 'nvfp4'):
            self.assertIsNone(plan.pool_budget_bytes(m, plan.GPUS['h200'], prec))
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = plan.main(['--model', 'qwen3.5-35b-a3b', '--gpu', 'h200', '--ep', '8'])
        self.assertEqual(rc, 0)
        self.assertIn('跳过容量计算', buf.getvalue())
        self.assertIn('每 rank 32 个', buf.getvalue())

    def test_17_cli_qwen38_h20_eagle(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = plan.main(['--model', 'qwen3.8-27b', '--gpu', 'h20-96', '--avg-len', '9216', '--spec', 'eagle'])
        self.assertEqual(rc, 0)
        out = buf.getvalue()
        self.assertIn('--mamba-full-memory-ratio 4.59', out)
        self.assertIn('[1, 2, 4, 8]', out)


if __name__ == '__main__':
    unittest.main()
