"""Unit tests for 27-multimodal-vlm/sim_vlm_radix.py (SGL-27)."""

from __future__ import annotations

import unittest

from sim_vlm_radix import (
    VLM_SPECS,
    ImagePayload,
    MultimodalRadixCache,
    build_multimodal_token_ids,
    compute_vlm_budget,
    estimate_vit_burst_gib,
    main,
    run_workload,
    simulate_mixed_chunk_schedule,
)


class TestImagePayloadAndHashing(unittest.TestCase):
    def test_visual_token_calculation_1280x720(self) -> None:
        img = ImagePayload("a", "https://x/a.png", 1280, 720)
        # ceil(1280/28)=46, ceil(720/28)=26 -> 46*26 = 1196
        self.assertEqual(img.visual_tokens, 1196)
        self.assertEqual(img.raw_patches, 1196 * 4)

    def test_visual_token_clamping_max_and_min(self) -> None:
        huge = ImagePayload("huge", "https://x/h.png", 4096, 4096, max_tokens=1280)
        self.assertLessEqual(huge.visual_tokens, 1280)
        tiny = ImagePayload("tiny", "https://x/t.png", 28, 28, min_tokens=64)
        self.assertEqual(tiny.visual_tokens, 64)

    def test_content_hash_invariant_across_url_rotation(self) -> None:
        img1 = ImagePayload("same_bytes", "https://cdn/1.png?sig=aaa", 1024, 768)
        img2 = ImagePayload("same_bytes", "https://cdn/1.png?sig=bbb", 1024, 768)
        self.assertEqual(img1.content_hash_pad_value(), img2.content_hash_pad_value())
        self.assertNotEqual(img1.url_hash_pad_value(), img2.url_hash_pad_value())
        self.assertLess(img1.content_hash_pad_value(), 0)

    def test_different_content_produces_distinct_pad_value(self) -> None:
        img1 = ImagePayload("img_01", "https://cdn/same.png", 1024, 768)
        img2 = ImagePayload("img_02", "https://cdn/same.png", 1024, 768)
        self.assertNotEqual(img1.content_hash_pad_value(), img2.content_hash_pad_value())


class TestMultimodalRadixCache(unittest.TestCase):
    def test_prefix_match_and_page_alignment(self) -> None:
        cache = MultimodalRadixCache(capacity_tokens=4096, page_size=16)
        sys_tok = list(range(100, 228))  # 128 tokens
        img = ImagePayload("doc1", "https://cdn/1.png", 640, 360)
        t1, _ = build_multimodal_token_ids(
            sys_tok, [img], list(range(500, 564)), mode="radix_content_hash"
        )
        added, _ = cache.insert(t1)
        self.assertEqual(added, (len(t1) // 16) * 16)

        t2, _ = build_multimodal_token_ids(
            sys_tok,
            [ImagePayload("doc1", "https://cdn/1.png?rot=2", 640, 360)],
            list(range(900, 964)),
            mode="radix_content_hash",
        )
        m = cache.match_prefix(t2)
        self.assertGreater(m.matched_image_tokens, 250)
        self.assertEqual(m.matched_tokens % 16, 0)

    def test_sibling_images_do_not_collide_on_vision_start_token(self) -> None:
        cache = MultimodalRadixCache(capacity_tokens=8192, page_size=16)
        sys_tok = list(range(100, 228))
        img_a = ImagePayload("img_a", "https://cdn/a.png", 640, 360)
        img_b = ImagePayload("img_b", "https://cdn/b.png", 640, 360)
        ta, _ = build_multimodal_token_ids(
            sys_tok, [img_a], list(range(500, 564)), mode="radix_content_hash"
        )
        tb, _ = build_multimodal_token_ids(
            sys_tok, [img_b], list(range(600, 664)), mode="radix_content_hash"
        )
        cache.insert(ta)
        added_b, _ = cache.insert(tb)
        self.assertGreater(added_b, 200)
        # Re-matching both A and B must hit their respective visual tokens
        ma = cache.match_prefix(ta)
        mb = cache.match_prefix(tb)
        self.assertEqual(ma.matched_tokens, (len(ta) // 16) * 16)
        self.assertEqual(mb.matched_tokens, (len(tb) // 16) * 16)

    def test_lock_ref_prevents_eviction_of_active_image_prefix(self) -> None:
        cache = MultimodalRadixCache(capacity_tokens=1024, page_size=16)
        seq_a = list(range(1, 65)) + [-100 - i for i in range(448)]  # 512 tokens
        seq_b = list(range(1, 65)) + [-9000 - i for i in range(448)]  # 512 tokens
        seq_c = list(range(1, 65)) + [-50000 - i for i in range(448)]  # 512 tokens

        _, node_a = cache.insert(seq_a)
        cache.inc_lock_ref(node_a)
        cache.insert(seq_b)
        # Inserting seq_c exceeds 1024 -> must evict unlocked seq_b, never locked seq_a
        cache.insert(seq_c)

        ma = cache.match_prefix(seq_a)
        mb = cache.match_prefix(seq_b)
        self.assertEqual(ma.matched_tokens, 512)
        self.assertEqual(mb.matched_tokens, 64)

        cache.dec_lock_ref(node_a)
        freed = cache.evict(512)
        self.assertGreaterEqual(freed, 448)

    def test_lock_ref_underflow_raises(self) -> None:
        cache = MultimodalRadixCache(capacity_tokens=512, page_size=16)
        _, node = cache.insert(list(range(1, 129)))
        with self.assertRaises(RuntimeError):
            cache.dec_lock_ref(node)

    def test_page_size_1_eliminates_boundary_page_loss(self) -> None:
        res_p16 = run_workload("multi_image_compare", "radix_content_hash", page_size=16)
        res_p1 = run_workload("multi_image_compare", "radix_content_hash", page_size=1)
        self.assertGreater(res_p1.vit_calls_saved_pct, res_p16.vit_calls_saved_pct)
        self.assertGreater(res_p1.vit_calls_saved_pct, 55.0)

    def test_invalid_cache_init_raises(self) -> None:
        with self.assertRaises(ValueError):
            MultimodalRadixCache(capacity_tokens=0)
        with self.assertRaises(ValueError):
            MultimodalRadixCache(capacity_tokens=1024, page_size=0)


class TestVlmMemoryLedger(unittest.TestCase):
    def test_qwen4_kv_per_token_matches_sgl26(self) -> None:
        spec = VLM_SPECS["qwen4-35b-a3b-fp8"]
        # 2 * 10 * 2 * 256 * 2 = 20480 B + 320 B indexer = 20800 B = 20.3125 KiB
        self.assertAlmostEqual(spec.kv_kib_per_tok, 20.3125, places=4)

    def test_non_windowed_vit_burst_exceeds_windowed(self) -> None:
        b_qwen = estimate_vit_burst_gib(VLM_SPECS["qwen3.8-27b-vl"], 16, 4096)
        b_intern = estimate_vit_burst_gib(VLM_SPECS["internvl3-78b"], 16, 4096)
        self.assertGreater(b_intern, b_qwen * 2.0)

    def test_hybrid_vlm_balance_ratio_drops_from_text_to_vlm(self) -> None:
        rep = compute_vlm_budget(VLM_SPECS["qwen4-35b-a3b-fp8"])
        self.assertGreater(rep.hybrid_state_ratio_text_1k, rep.hybrid_state_ratio_vlm_6k * 5.0)
        self.assertEqual(rep.kv_capacity_tokens % 64, 0)

    def test_recommended_mem_fraction_drops_with_heavy_vit(self) -> None:
        rep_light = compute_vlm_budget(
            VLM_SPECS["internvl3-78b"], images_in_batch=2, resolution=(640, 360)
        )
        rep_heavy = compute_vlm_budget(
            VLM_SPECS["internvl3-78b"], images_in_batch=16, resolution=(1920, 1080)
        )
        self.assertLess(rep_heavy.recommended_mem_frac, rep_light.recommended_mem_frac)


class TestMixedChunkAndWorkloads(unittest.TestCase):
    def test_chunked_vit_cap_reduces_decode_itl_p99_and_vit_burst(self) -> None:
        unchunked = simulate_mixed_chunk_schedule(-1, 16, "unchunked")
        balanced = simulate_mixed_chunk_schedule(4096, 2, "balanced")
        itl_first = simulate_mixed_chunk_schedule(2048, 1, "itl_first")

        self.assertLess(balanced.decode_itl_p99_ms, unchunked.decode_itl_p99_ms * 0.5)
        self.assertLess(itl_first.decode_itl_p99_ms, balanced.decode_itl_p99_ms)
        self.assertLess(itl_first.peak_vit_burst_gib, unchunked.peak_vit_burst_gib * 0.2)
        self.assertGreater(itl_first.vlm_ttft_p50_ms, unchunked.vlm_ttft_p50_ms)

    def test_radix_content_hash_beats_url_cache_and_no_cache(self) -> None:
        for wl in ("multi_turn_vqa", "multi_image_compare", "video_frame_window"):
            r_none = run_workload(wl, "no_cache")
            r_url = run_workload(wl, "url_cache")
            r_radix = run_workload(wl, "radix_content_hash")

            self.assertEqual(r_none.visual_hit_pct, 0.0)
            self.assertGreater(r_radix.visual_hit_pct, r_url.visual_hit_pct + 15.0)
            self.assertLess(r_radix.mean_ttft_ms, r_none.mean_ttft_ms * 0.70)

    def test_cli_main_all_scenarios_succeed(self) -> None:
        for sc in ("radix", "budget", "chunk", "workload"):
            self.assertEqual(main(["--scenario", sc]), 0)


if __name__ == "__main__":
    unittest.main()
