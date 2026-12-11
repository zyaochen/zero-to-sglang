"""SGL-26 plan.py 单元测试：python3 -m unittest test_plan -v"""
import io
import os
import sys
import unittest
from contextlib import redirect_stdout

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import plan  # noqa: E402


class TestQwen4Geometry(unittest.TestCase):
    def test_layer_split_and_page_size(self):
        self.assertEqual((plan.LAYERS, plan.GDN_LAYERS, plan.QSA_LAYERS), (40, 30, 10))
        self.assertEqual(plan.PAGE_SIZE_QSA, 64)
        self.assertEqual(plan.MAX_POS, 1_048_576)

    def test_checkpoint_split(self):
        for k, c in plan.CKPT.items():
            self.assertEqual(c['gpu_bytes'] + c['ple_bytes'], c['total_bytes'], k)
        self.assertAlmostEqual(plan.CKPT['bf16']['total_bytes'] / plan.GIB, 105.84, places=2)
        self.assertAlmostEqual(plan.CKPT['fp8']['total_bytes'] / plan.GIB, 56.03, places=2)
        self.assertAlmostEqual(plan.CKPT['nvfp4']['total_bytes'] / plan.GIB, 43.64, places=2)

    def test_state_slot_bytes_bf16_vs_fp32(self):
        bf16 = plan.state_bytes_per_slot('bfloat16') / plan.MIB
        fp32 = plan.state_bytes_per_slot('float32') / plan.MIB
        self.assertAlmostEqual(bf16, 31.55, places=2)
        self.assertAlmostEqual(fp32, 61.55, places=2)

    def test_kv_bytes_bf16_main_plus_fp8_indexer(self):
        # 20 KiB main + 320 B indexer = 20800 B (20.3125 KiB)
        self.assertEqual(plan.kv_bytes_per_token('fp8_e4m3', 1), 20_800)
        self.assertEqual(plan.kv_bytes_per_token('bf16', 1), 21_120)
        # TP2 splits 2 KV heads -> 10 KiB main + 320 B indexer = 10560 B
        self.assertEqual(plan.kv_bytes_per_token('fp8_e4m3', 2), 10_560)


class TestPlacementAndPlans(unittest.TestCase):
    def test_default_ple_offload_rules(self):
        self.assertTrue(plan.default_ple_offload('bf16', 'h200'))
        self.assertFalse(plan.default_ple_offload('fp8', 'h200'))
        self.assertFalse(plan.default_ple_offload('nvfp4', 'rtx-pro-6000'))
        self.assertTrue(plan.default_ple_offload('nvfp4', 'rtx5090'))

    def test_rtx5090_fits_nvfp4_offload_not_fp8(self):
        r_nv = plan.memory_plan('rtx5090', 'nvfp4', 'mtp', mamba_strategy='radix_off')
        r_fp8 = plan.memory_plan('rtx5090', 'fp8', 'none')
        self.assertTrue(r_nv['fits'])
        self.assertFalse(r_fp8['fits'])

    def test_pro6000_keeps_nvfp4_and_ple_on_gpu(self):
        r = plan.memory_plan('rtx-pro-6000', 'nvfp4', 'dflash2')
        self.assertFalse(r['ple_offload'])
        self.assertEqual(r['host_ple_gib'], 0.0)
        self.assertTrue(r['fits'])
        self.assertGreater(r['rest_gib'], 30.0)

    def test_h200_bf16_auto_offloads_ple(self):
        r = plan.memory_plan('h200', 'bf16', 'mtp')
        self.assertTrue(r['ple_offload'])
        self.assertAlmostEqual(r['host_ple_gib'], 38.15, places=2)
        self.assertTrue(r['fits'])

    def test_dgx_spark_bf16_uses_file_backend(self):
        cmd = plan.serve_command('dgx-spark', 'bf16', 'mtp')
        self.assertIn('--ple-offload-backend file', cmd)
        self.assertIn('--mem-fraction-static 0.7', cmd)

    def test_serve_command_strategies(self):
        c_mtp = plan.serve_command('h200', 'fp8', 'mtp')
        self.assertIn('--speculative-algorithm NEXTN', c_mtp)
        self.assertIn('--qsa-indexer-dtype fp8_e4m3', c_mtp)
        c_df = plan.serve_command('rtx-pro-6000', 'nvfp4', 'dflash2')
        self.assertIn('--speculative-algorithm DFLASH', c_df)
        self.assertIn('--speculative-dflash-block-size 8', c_df)
        self.assertIn('--speculative-use-block-verification', c_df)
        self.assertIn('--no-ple-offload-embedding', c_df)

    def test_cli_runs(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = plan.main(['--gpu', 'rtx5090', '--quant', 'nvfp4', '--strategy', 'mtp'])
        self.assertEqual(rc, 0)
        self.assertIn('--ple-offload-embedding', buf.getvalue())

    def test_cookbook_flag(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = plan.main(['--cookbook'])
        self.assertEqual(rc, 0)
        self.assertIn('248.74', buf.getvalue())
        self.assertIn('320.3', buf.getvalue())


if __name__ == '__main__':
    unittest.main()
