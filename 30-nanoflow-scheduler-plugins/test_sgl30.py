#!/usr/bin/env python3
"""Unit tests for SGL-30 simulator (sim_nanoflow_scheduler.py)."""

import math
import unittest

from sim_nanoflow_scheduler import (
    BudgetState,
    EntryPointSpec,
    LazyPluginRegistry,
    NanoFlowSpec,
    PrefillRequest,
    SymbolicTensorMatcher,
    TensorDesc,
    cp_zigzag_balance,
    decode_cp_lse_merge,
    eplb_greedy_replicas,
    hrrn_priority,
    in_batch_prefix_dedup_savings,
    nanoflow_ablation_ledger,
    nanoflow_cost_model,
    paged_align,
    prefill_adder_try_add,
    tbo_decode_benefit_pct,
)


class TestSGL30NanoFlowScheduler(unittest.TestCase):
    def test_prefill_adder_chunked_commit_and_final_reserve(self) -> None:
        b = BudgetState(4096, 2048, 8192, 16384, page_size=16)
        r = PrefillRequest("r1", 3000, 0, 512)
        st1, take1, kv1 = prefill_adder_try_add(r, b)
        # Committed 2048 tokens even though status is OTHER (chunk budget exhausted)
        self.assertEqual(st1, "OTHER")
        self.assertEqual(take1, 2048)
        self.assertEqual(kv1, 2048)  # intermediate chunk reserves 0 output
        self.assertEqual(r.uncached_remaining, 952)

        b.rem_chunk_tokens = 2048
        b.rem_input_tokens = 4096
        st2, take2, kv2 = prefill_adder_try_add(r, b)
        self.assertEqual(st2, "CONTINUE")
        self.assertEqual(take2, 952)
        self.assertEqual(kv2, paged_align(952, 16) + 512)
        self.assertEqual(r.uncached_remaining, 0)

    def test_in_batch_prefix_dedup_44_percent(self) -> None:
        res = in_batch_prefix_dedup_savings(4, 4096, 1024)
        self.assertAlmostEqual(res["saved_pct"], 60.0, places=1)
        # 4 reqs with 2048 shared + 1024 suffix: naive=12288, dedup=6144 -> 50%
        # 4 reqs with 1024 shared + 1024 suffix: naive=8192, dedup=5120 -> 37.5%
        # 4 reqs with 4096 shared + 2048 suffix: naive=24576, dedup=12288 -> 50%
        # 4 reqs with 1600 shared + 1100 suffix -> exact ratio check
        res2 = in_batch_prefix_dedup_savings(4, 2400, 1650)
        self.assertAlmostEqual(res2["saved_pct"], 44.44, places=1)

    def test_hrrn_prevents_starvation(self) -> None:
        short_new = PrefillRequest("short", 512, 0, 128, arrival_processed_tokens=10000)
        long_old = PrefillRequest("long", 4096, 0, 128, arrival_processed_tokens=0)
        self.assertGreater(hrrn_priority(long_old, 10000), hrrn_priority(short_new, 10000))

    def test_nanoflow_cost_model_and_ablation(self) -> None:
        spec = NanoFlowSpec("LLaMA-2-70B", 70.0, 80, 8192, 8, 989.0, 3350.0, 450.0)
        nf = nanoflow_cost_model(spec, batch_dense=2048, kv_read_gb_per_gpu=42.0)
        self.assertLess(nf["t_r"], 1.0)  # Compute headroom required for NanoFlow
        self.assertGreater(nf["speedup_vs_serial"], 1.1)
        self.assertLess(nf["peak_util_pct"], 100.0)

        ab = nanoflow_ablation_ledger()
        self.assertLess(ab[1][1], 1.0)  # Split without overlap degrades (-13.2%)
        self.assertGreater(ab[3][1], ab[2][1])

    def test_tbo_decode_inflection(self) -> None:
        self.assertLess(tbo_decode_benefit_pct(32), -20.0)
        self.assertGreater(tbo_decode_benefit_pct(256), 20.0)

    def test_eplb_greedy_improves_balance(self) -> None:
        res = eplb_greedy_replicas([400.0, 200.0, 100.0, 50.0], extra_slots=3)
        self.assertEqual(sum(res["replicas"]), 7)
        self.assertGreater(res["after_balance"], res["before_balance"])
        self.assertLess(res["max_load_after"], res["max_load_before"])

    def test_cp_zigzag_and_lse_merge_exact(self) -> None:
        zz = cp_zigzag_balance(32768, 8)
        self.assertGreater(zz["naive_imbalance"], 1.7)
        self.assertAlmostEqual(zz["zigzag_imbalance"], 1.0, places=6)

        q = [0.2, -0.4, 0.7, 0.1]
        keys = [[math.sin(i * 0.3 + j) for j in range(4)] for i in range(48)]
        vals = [[math.cos(i * 0.5 - j) for j in range(4)] for i in range(48)]
        _, err = decode_cp_lse_merge(q, keys, vals, cp_size=4)
        self.assertLess(err, 1e-14)

    def test_tvm_ffi_symbolic_matcher(self) -> None:
        m = SymbolicTensorMatcher()
        m.match(TensorDesc("a", (64, 128), "bf16", "cuda:0", 3), ("M", "K"), dtype="bf16")
        m.match(TensorDesc("b", (128, 32), "bf16", "cuda:0", 3), ("K", "N"), dtype="bf16")
        self.assertEqual(m.sym_dims, {"M": 64, "K": 128, "N": 32})

        with self.assertRaises(ValueError):
            m.match(TensorDesc("bad_k", (64, 32), "bf16", "cuda:0", 3), ("K", "N"), dtype="bf16")
        with self.assertRaises(ValueError):
            m.match(TensorDesc("bad_stream", (128, 32), "bf16", "cuda:0", 9), ("K", "N"), dtype="bf16")

    def test_lazy_plugin_registry_skips_unselected_and_missing_pkg(self) -> None:
        reg = LazyPluginRegistry(
            entry_points=[
                EntryPointSpec("sglang.srt.platforms", "npu", "npu:act", lambda: "npu", "npu_sdk"),
                EntryPointSpec("sglang.srt.plugins", "p_ok", "ok:reg", lambda: "ok"),
                EntryPointSpec("sglang.srt.plugins", "p_skip", "skip:reg", lambda: "skip"),
            ],
            installed_pkgs=set(),
        )
        self.assertEqual(reg.discover_and_activate("sglang.srt.platforms", "npu"), [])
        self.assertEqual(reg.discover_and_activate("sglang.srt.plugins", "p_ok"), ["ok"])
        self.assertEqual(reg.loaded_modules, ["ok:reg"])


if __name__ == "__main__":
    unittest.main()
