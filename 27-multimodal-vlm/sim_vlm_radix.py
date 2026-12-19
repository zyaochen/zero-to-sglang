#!/usr/bin/env python3
"""Offline CPU simulator for SGL-27: Multimodal VLM Serving in SGLang.

Models four core mechanisms from SGLang SRT (v1.0.0 baseline, commit 13e05b5):
1. Content-hash image placeholder (`pad_value`) + unified text/image RadixCache
   using page-aligned child keys (`tuple(key[:page_size])`), reference-count
   locking, and image-weighted LRU leaf eviction.
2. ViT activation burst + KV pool + hybrid GDN state-slot dual memory ledger.
3. Mixed chunked prefill (`PrefillAdder`) with atomic ViT image encoding budget
   and its Pareto trade-off between co-batched decode ITL and VLM TTFT.
4. End-to-end workload comparison across three cache modes:
   no_cache vs url_cache vs radix_content_hash.

Pure Python standard library; zero GPU or third-party dependencies.
"""

from __future__ import annotations

import argparse
import hashlib
import heapq
import math
import random
from dataclasses import dataclass, field

# ---------------------------------------------------------------------------
# 1. Multimodal image representation & dynamic resolution tiling
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ImagePayload:
    """Simulated image payload with pixel dimensions and logical content identity."""

    content_id: str
    url: str
    width: int
    height: int
    patch_size: int = 14
    merge_size: int = 2
    max_tokens: int = 1280
    min_tokens: int = 64

    @property
    def visual_tokens(self) -> int:
        """Compute merged visual token count using Qwen-VL 28x28 stride."""
        stride = self.patch_size * self.merge_size
        grid_w = max(1, math.ceil(self.width / stride))
        grid_h = max(1, math.ceil(self.height / stride))
        raw = grid_w * grid_h
        if raw > self.max_tokens:
            scale = math.sqrt(self.max_tokens / raw)
            grid_w = max(1, int(grid_w * scale))
            grid_h = max(1, int(grid_h * scale))
            raw = grid_w * grid_h
        return max(self.min_tokens, raw)

    @property
    def raw_patches(self) -> int:
        """Number of unmerged ViT patches fed into the vision encoder."""
        return self.visual_tokens * (self.merge_size * self.merge_size)

    def content_hash_pad_value(self) -> int:
        """Derive a negative 61-bit integer pad_value from pixel content identity.

        In SGLang (`srt/managers/mm_utils.py`), image placeholder tokens in
        `input_ids` are replaced by hash-derived `pad_value` integers so that
        RadixCache distinguishes different images while matching identical
        images regardless of CDN URL re-signing or base64 transport.
        """
        digest = hashlib.sha256(
            f"img:{self.content_id}:{self.width}x{self.height}".encode()
        ).digest()
        val = int.from_bytes(digest[:8], "big") & ((1 << 61) - 1)
        return -(val + 1)

    def url_hash_pad_value(self) -> int:
        """Derive pad_value strictly from URL string (misses on re-signed URLs)."""
        digest = hashlib.sha256(f"url:{self.url}".encode()).digest()
        val = int.from_bytes(digest[:8], "big") & ((1 << 61) - 1)
        return -(val + 1)

    def expand_placeholder_tokens(self, mode: str) -> list[int]:
        """Expand image into per-token placeholder IDs for the Radix tree."""
        n = self.visual_tokens
        if mode == "no_cache":
            return [0] * n
        base = (
            self.content_hash_pad_value()
            if mode == "radix_content_hash"
            else self.url_hash_pad_value()
        )
        return [base - (idx % 16384) for idx in range(n)]


def build_multimodal_token_ids(
    system_tokens: list[int],
    images: list[ImagePayload],
    tail_tokens: list[int],
    mode: str,
    request_nonce: int = 0,
) -> tuple[list[int], set[int]]:
    """Build unified token sequence mixing text IDs (>0) and image pad_values (<0)."""
    tokens: list[int] = list(system_tokens)
    image_positions: set[int] = set()
    img_start_marker = 151652  # <|vision_start|>
    img_end_marker = 151653  # <|vision_end|>

    for img_idx, img in enumerate(images):
        tokens.append(img_start_marker)
        if mode == "no_cache":
            ephemeral_base = -(
                ((request_nonce + 1) * 1_000_000) + (img_idx + 1) * 10_000
            )
            placeholders = [ephemeral_base - i for i in range(img.visual_tokens)]
        else:
            placeholders = img.expand_placeholder_tokens(mode)
        start_pos = len(tokens)
        tokens.extend(placeholders)
        for pos in range(start_pos, start_pos + len(placeholders)):
            image_positions.add(pos)
        tokens.append(img_end_marker)

    tokens.extend(tail_tokens)
    return tokens, image_positions


# ---------------------------------------------------------------------------
# 2. Unified Multimodal RadixCache with page-keyed children, locking, LRU
# ---------------------------------------------------------------------------


@dataclass
class RadixNode:
    """Node in the compressed prefix tree storing text and image pad_value keys."""

    node_id: int
    key: tuple[int, ...] = ()
    parent: RadixNode | None = None
    children: dict[tuple[int, ...], RadixNode] = field(default_factory=dict)
    lock_ref: int = 0
    last_access_time: int = 0
    image_token_count: int = 0

    @property
    def length(self) -> int:
        return len(self.key)

    def is_leaf(self) -> bool:
        return len(self.children) == 0


@dataclass(frozen=True)
class MatchResult:
    """Result of matching a multimodal prompt against RadixCache."""

    matched_tokens: int
    matched_image_tokens: int
    matched_text_tokens: int
    last_node: RadixNode


class MultimodalRadixCache:
    """RadixCache supporting mixed text tokens and negative image hash IDs.

    Mirrors SGLang's `srt/mem_cache/radix_cache.py`: when `page_size > 1`,
    child edges are indexed by their first full page `tuple(key[:page_size])`
    so two different images sharing a leading `<|vision_start|>` token inside
    the same page become distinct siblings rather than colliding on token 0.
    """

    def __init__(
        self,
        capacity_tokens: int,
        page_size: int = 1,
        image_evict_weight: float = 1.0,
    ) -> None:
        if capacity_tokens <= 0:
            raise ValueError("capacity_tokens must be positive")
        if page_size <= 0:
            raise ValueError("page_size must be positive")
        self.capacity_tokens = capacity_tokens
        self.page_size = page_size
        self.image_evict_weight = image_evict_weight
        self._next_id = 1
        self._clock = 0
        self.root = RadixNode(node_id=0, key=(), lock_ref=1)
        self.total_cached_tokens = 0
        self.evicted_tokens = 0
        self.evicted_image_tokens = 0

    def _tick(self) -> int:
        self._clock += 1
        return self._clock

    def _align_down(self, n: int) -> int:
        return (n // self.page_size) * self.page_size

    def _child_key(self, seq: tuple[int, ...] | list[int], start: int = 0) -> tuple[int, ...]:
        return tuple(seq[start : start + self.page_size])

    def _new_node(
        self, key: tuple[int, ...], parent: RadixNode, access_time: int
    ) -> RadixNode:
        img_cnt = sum(1 for t in key if t < 0)
        node = RadixNode(
            node_id=self._next_id,
            key=key,
            parent=parent,
            last_access_time=access_time,
            image_token_count=img_cnt,
        )
        self._next_id += 1
        return node

    def _split_node(self, node: RadixNode, split_len: int) -> RadixNode:
        """Split `node` at page-aligned `split_len`, returning upper parent."""
        assert 0 < split_len < len(node.key)
        assert split_len % self.page_size == 0
        parent = node.parent
        assert parent is not None
        upper_key = node.key[:split_len]
        lower_key = node.key[split_len:]

        upper = self._new_node(upper_key, parent, node.last_access_time)
        upper.lock_ref = node.lock_ref
        parent.children[self._child_key(upper_key)] = upper

        node.key = lower_key
        node.parent = upper
        node.image_token_count = sum(1 for t in lower_key if t < 0)
        upper.children[self._child_key(lower_key)] = node
        return upper

    def match_prefix(self, tokens: list[int]) -> MatchResult:
        """Find longest cached prefix (aligned down to page_size)."""
        now = self._tick()
        node = self.root
        idx = 0
        aligned_total = self._align_down(len(tokens))
        matched_img = 0
        matched_txt = 0

        while idx < aligned_total:
            ck = self._child_key(tokens, idx)
            child = node.children.get(ck)
            if child is None:
                break
            child.last_access_time = now
            ckey = child.key
            common = 0
            limit = min(len(ckey), aligned_total - idx)
            while common < limit and ckey[common] == tokens[idx + common]:
                common += 1

            aligned_common = self._align_down(common)
            if aligned_common < len(ckey):
                if aligned_common == 0:
                    break
                child = self._split_node(child, aligned_common)
                matched_img += child.image_token_count
                matched_txt += len(child.key) - child.image_token_count
                idx += aligned_common
                node = child
                break

            matched_img += child.image_token_count
            matched_txt += len(ckey) - child.image_token_count
            idx += len(ckey)
            node = child

        return MatchResult(
            matched_tokens=idx,
            matched_image_tokens=matched_img,
            matched_text_tokens=matched_txt,
            last_node=node,
        )

    def inc_lock_ref(self, node: RadixNode) -> None:
        """Lock path from node to root to protect in-flight KV slots."""
        curr: RadixNode | None = node
        while curr is not None and curr is not self.root:
            curr.lock_ref += 1
            curr = curr.parent

    def dec_lock_ref(self, node: RadixNode) -> None:
        """Release path lock once request completes or retracts."""
        curr: RadixNode | None = node
        while curr is not None and curr is not self.root:
            if curr.lock_ref <= 0:
                raise RuntimeError("lock_ref underflow")
            curr.lock_ref -= 1
            curr = curr.parent

    def insert(self, tokens: list[int]) -> tuple[int, RadixNode]:
        """Insert page-aligned prefix of tokens into RadixCache."""
        aligned_len = self._align_down(len(tokens))
        if aligned_len == 0:
            return 0, self.root

        seq = tokens[:aligned_len]
        now = self._tick()
        node = self.root
        idx = 0

        while idx < aligned_len:
            ck = self._child_key(seq, idx)
            child = node.children.get(ck)
            if child is None:
                rem = tuple(seq[idx:])
                need = len(rem)
                if self.total_cached_tokens + need > self.capacity_tokens:
                    self.evict(self.total_cached_tokens + need - self.capacity_tokens)
                avail = self._align_down(
                    max(0, self.capacity_tokens - self.total_cached_tokens)
                )
                if avail == 0:
                    return 0, node
                rem = rem[:avail]
                new_leaf = self._new_node(rem, node, now)
                node.children[self._child_key(rem)] = new_leaf
                self.total_cached_tokens += len(rem)
                return len(rem), new_leaf

            child.last_access_time = now
            ckey = child.key
            common = 0
            limit = min(len(ckey), aligned_len - idx)
            while common < limit and ckey[common] == seq[idx + common]:
                common += 1

            aligned_common = self._align_down(common)
            if aligned_common < len(ckey):
                assert aligned_common >= self.page_size
                child = self._split_node(child, aligned_common)
                idx += aligned_common
                node = child
                continue

            idx += len(ckey)
            node = child

        return 0, node

    def _effective_evict_ts(self, node: RadixNode) -> float:
        img_ratio = node.image_token_count / max(1, node.length)
        return node.last_access_time + (
            (self.image_evict_weight - 1.0) * img_ratio * 25.0
        )

    def _collect_evictable_leaves(self) -> list[tuple[float, int, RadixNode]]:
        heap: list[tuple[float, int, RadixNode]] = []
        stack = list(self.root.children.values())
        while stack:
            n = stack.pop()
            if n.is_leaf():
                if n.lock_ref == 0:
                    heapq.heappush(heap, (self._effective_evict_ts(n), n.node_id, n))
            else:
                stack.extend(n.children.values())
        return heap

    def evict(self, num_tokens: int) -> int:
        """Evict unlocked leaves in LRU order until `num_tokens` are freed."""
        freed = 0
        heap = self._collect_evictable_leaves()
        while freed < num_tokens and heap:
            _, _, leaf = heapq.heappop(heap)
            if leaf.lock_ref > 0 or not leaf.is_leaf() or leaf.parent is None:
                continue
            parent = leaf.parent
            del parent.children[self._child_key(leaf.key)]
            freed += leaf.length
            self.total_cached_tokens -= leaf.length
            self.evicted_tokens += leaf.length
            self.evicted_image_tokens += leaf.image_token_count
            if parent is not self.root and parent.is_leaf() and parent.lock_ref == 0:
                heapq.heappush(
                    heap, (self._effective_evict_ts(parent), parent.node_id, parent)
                )
        return freed


# ---------------------------------------------------------------------------
# 3. VLM Dual Memory Ledger (ViT activation burst + KV pool + GDN state slots)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VlmModelSpec:
    """Architecture and memory parameters for representative VLMs."""

    name: str
    gpu_vram_gib: float
    tp: int
    llm_weights_gib_per_gpu: float
    vit_weights_gib: float
    vit_hidden: int
    vit_layers: int
    vit_windowed: bool
    full_attn_layers: int
    kv_heads_per_gpu: int
    head_dim: int
    kv_bytes_per_elem: int
    indexer_bytes_per_tok: int = 0
    gdn_state_mib_per_slot: float = 0.0
    page_size: int = 16

    @property
    def kv_kib_per_tok(self) -> float:
        """KV cache bytes per token per GPU in KiB."""
        full_kv_bytes = (
            2
            * self.full_attn_layers
            * self.kv_heads_per_gpu
            * self.head_dim
            * self.kv_bytes_per_elem
        )
        return (full_kv_bytes + self.indexer_bytes_per_tok) / 1024.0


VLM_SPECS: dict[str, VlmModelSpec] = {
    "qwen2.5-vl-7b": VlmModelSpec(
        name="Qwen2.5-VL-7B (BF16, 1xH100 80G)",
        gpu_vram_gib=80.0,
        tp=1,
        llm_weights_gib_per_gpu=14.20,
        vit_weights_gib=1.35,
        vit_hidden=1280,
        vit_layers=32,
        vit_windowed=True,
        full_attn_layers=28,
        kv_heads_per_gpu=4,
        head_dim=128,
        kv_bytes_per_elem=2,
        page_size=16,
    ),
    "qwen3.8-27b-vl": VlmModelSpec(
        name="Qwen3.8-27B Hybrid VLM (FP8, 1xH100 80G)",
        gpu_vram_gib=80.0,
        tp=1,
        llm_weights_gib_per_gpu=26.10,
        vit_weights_gib=0.81,
        vit_hidden=1152,
        vit_layers=27,
        vit_windowed=True,
        full_attn_layers=16,
        kv_heads_per_gpu=4,
        head_dim=256,
        kv_bytes_per_elem=2,
        gdn_state_mib_per_slot=52.50,
        page_size=16,
    ),
    "qwen4-35b-a3b-fp8": VlmModelSpec(
        name="Qwen4-35B-A3B VLM (FP8, 1xH200 141G)",
        gpu_vram_gib=141.0,
        tp=1,
        llm_weights_gib_per_gpu=55.22,
        vit_weights_gib=0.81,
        vit_hidden=1152,
        vit_layers=27,
        vit_windowed=True,
        full_attn_layers=10,
        kv_heads_per_gpu=2,
        head_dim=256,
        kv_bytes_per_elem=2,
        indexer_bytes_per_tok=320,
        gdn_state_mib_per_slot=31.55,
        page_size=64,
    ),
    "internvl3-78b": VlmModelSpec(
        name="InternVL3-78B (BF16, TP4 H100 80G)",
        gpu_vram_gib=80.0,
        tp=4,
        llm_weights_gib_per_gpu=36.50,
        vit_weights_gib=11.18,
        vit_hidden=3200,
        vit_layers=45,
        vit_windowed=False,
        full_attn_layers=80,
        kv_heads_per_gpu=2,
        head_dim=128,
        kv_bytes_per_elem=2,
        page_size=16,
    ),
}


@dataclass(frozen=True)
class BudgetReport:
    """Memory and capacity ledger for a VLM under a specific visual batch load."""

    model_name: str
    kv_kib_per_tok: float
    vit_burst_gib: float
    mm_embed_cache_gib: float
    recommended_mem_frac: float
    kv_pool_gib: float
    kv_capacity_tokens: int
    hybrid_state_ratio_text_1k: float
    hybrid_state_ratio_vlm_6k: float


def estimate_vit_burst_gib(
    spec: VlmModelSpec, images_in_batch: int, raw_patches_per_img: int
) -> float:
    """Estimate peak transient VRAM during ViT forward pass (BF16 activations).

    Models peak live activation buffers (QKV + MLP intermediate + residual/norm
    + pixel staging) multiplied by a 1.45x PyTorch caching allocator headroom
    factor for variable-resolution image tensors.
    """
    total_patches = images_in_batch * raw_patches_per_img
    linear_bytes = total_patches * spec.vit_hidden * 14 * 2
    attn_extra = (
        0
        if spec.vit_windowed
        else images_in_batch * (raw_patches_per_img * 1536 * 2)
    )
    pixel_staging = images_in_batch * raw_patches_per_img * (14 * 14 * 3 * 4)
    total_bytes = (linear_bytes + attn_extra + pixel_staging) * 1.45
    return total_bytes / (1024**3)


def compute_vlm_budget(
    spec: VlmModelSpec,
    images_in_batch: int = 16,
    resolution: tuple[int, int] = (1920, 1080),
    embed_cache_images: int = 128,
) -> BudgetReport:
    """Compute ViT burst, recommended `--mem-fraction-static`, and KV pool capacity."""
    sample_img = ImagePayload(
        content_id="sample",
        url="https://example.com/sample.png",
        width=resolution[0],
        height=resolution[1],
    )
    vit_burst = estimate_vit_burst_gib(
        spec, images_in_batch, sample_img.raw_patches
    )
    mm_embed_gib = (
        embed_cache_images * sample_img.visual_tokens * 4096 * 2
    ) / (1024**3)

    # Reserve CUDA context (1.5 GiB) + LLM prefill/CUDA Graph workspace (6.0 GiB) + ViT burst
    cuda_and_act_reserve = 1.5 + 6.0 + vit_burst
    max_static_gib = max(0.0, spec.gpu_vram_gib - cuda_and_act_reserve)
    rec_frac = round(min(0.88, max_static_gib / spec.gpu_vram_gib), 2)

    static_budget = spec.gpu_vram_gib * rec_frac
    weights_total = spec.llm_weights_gib_per_gpu + (
        spec.vit_weights_gib if spec.tp == 1 else spec.vit_weights_gib / 2.0
    )
    pool_gib = max(0.0, static_budget - weights_total - mm_embed_gib)

    if spec.gdn_state_mib_per_slot > 0:
        kv_1k_mib = (1024 * spec.kv_kib_per_tok) / 1024.0
        kv_6k_mib = (6144 * spec.kv_kib_per_tok) / 1024.0
        r_1k = spec.gdn_state_mib_per_slot / kv_1k_mib
        r_6k = spec.gdn_state_mib_per_slot / kv_6k_mib
        kv_only_gib = pool_gib * (1.0 / (1.0 + r_6k))
    else:
        r_1k = 0.0
        r_6k = 0.0
        kv_only_gib = pool_gib

    kv_tokens = int((kv_only_gib * (1024**2)) / spec.kv_kib_per_tok)
    kv_tokens = (kv_tokens // spec.page_size) * spec.page_size

    return BudgetReport(
        model_name=spec.name,
        kv_kib_per_tok=spec.kv_kib_per_tok,
        vit_burst_gib=vit_burst,
        mm_embed_cache_gib=mm_embed_gib,
        recommended_mem_frac=rec_frac,
        kv_pool_gib=kv_only_gib,
        kv_capacity_tokens=kv_tokens,
        hybrid_state_ratio_text_1k=r_1k,
        hybrid_state_ratio_vlm_6k=r_6k,
    )


# ---------------------------------------------------------------------------
# 4. Mixed-Chunk PrefillAdder Simulator with Atomic Image ViT Budget
# ---------------------------------------------------------------------------


@dataclass
class SimRequest:
    """Request entering the mixed-chunk scheduler."""

    req_id: int
    is_vlm: bool
    arrival_ms: float
    uncached_text_tokens: int
    uncached_images: int
    tokens_per_image: int
    decode_steps: int
    vit_done_images: int = 0
    prefill_done_tokens: int = 0
    decode_done: int = 0
    first_token_ms: float | None = None

    @property
    def total_uncached_tokens(self) -> int:
        return (
            self.uncached_text_tokens
            + self.uncached_images * self.tokens_per_image
        )

    @property
    def remaining_prefill(self) -> int:
        return max(0, self.total_uncached_tokens - self.prefill_done_tokens)

    @property
    def remaining_images(self) -> int:
        return max(0, self.uncached_images - self.vit_done_images)


@dataclass(frozen=True)
class ChunkSimMetrics:
    """Summary metrics for one chunked-prefill + ViT-budget policy."""

    label: str
    chunk_size: int
    max_vit_imgs_per_step: int
    decode_itl_p50_ms: float
    decode_itl_p99_ms: float
    vlm_ttft_p50_ms: float
    vlm_ttft_p95_ms: float
    text_ttft_p50_ms: float
    peak_vit_burst_gib: float


def percentile(values: list[float], p: float) -> float:
    """Nearest-rank percentile for non-empty float list."""
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, math.ceil((p / 100.0) * len(s)) - 1))
    return s[idx]


def simulate_mixed_chunk_schedule(
    chunk_size: int,
    max_vit_imgs_per_step: int,
    label: str,
    seed: int = 42,
) -> ChunkSimMetrics:
    """Simulate mixed chunked prefill (decode + text prefill + VLM prefill).

    An uncached image must be encoded atomically by ViT before its visual
    tokens enter LLM prefill (`vit_ms_per_img = 14.5 ms` for 1280x720 on H100).
    """
    rng = random.Random(seed)
    spec = VLM_SPECS["qwen3.8-27b-vl"]
    raw_patches = 1196 * 4

    requests: list[SimRequest] = []
    t = 0.0
    for i in range(60):
        t += rng.uniform(55.0, 95.0)
        is_vlm = i % 3 == 0  # 33% VLM requests with 4-8 images
        if is_vlm:
            n_imgs = rng.choice([4, 6, 8])
            req = SimRequest(
                req_id=i,
                is_vlm=True,
                arrival_ms=t,
                uncached_text_tokens=rng.randint(256, 768),
                uncached_images=n_imgs,
                tokens_per_image=1196,
                decode_steps=36,
            )
        else:
            req = SimRequest(
                req_id=i,
                is_vlm=False,
                arrival_ms=t,
                uncached_text_tokens=rng.randint(512, 1280),
                uncached_images=0,
                tokens_per_image=0,
                decode_steps=36,
            )
        requests.append(req)

    base_decode_ms = 11.5
    decode_per_req_ms = 0.18
    prefill_ms_per_1k_tok = 9.2
    vit_ms_per_img = 14.5

    now_ms = 0.0
    waiting: list[SimRequest] = []
    running: list[SimRequest] = []
    next_idx = 0
    decode_itls: list[float] = []
    peak_vit_imgs = 0

    while next_idx < len(requests) or waiting or running:
        while next_idx < len(requests) and requests[next_idx].arrival_ms <= now_ms:
            waiting.append(requests[next_idx])
            next_idx += 1

        if not waiting and not running:
            now_ms = requests[next_idx].arrival_ms
            continue

        active_decodes = len(running)
        rem_tok_budget = 1_000_000 if chunk_size < 0 else chunk_size
        rem_vit_budget = max_vit_imgs_per_step

        step_prefill_tokens = 0
        step_vit_imgs = 0
        newly_finished_prefill: list[SimRequest] = []

        still_waiting: list[SimRequest] = []
        for req in waiting:
            if rem_tok_budget <= 0:
                still_waiting.append(req)
                continue

            if req.remaining_images > 0:
                if rem_vit_budget <= 0:
                    still_waiting.append(req)
                    continue
                if chunk_size < 0:
                    imgs_take = req.remaining_images
                    tok_take = req.remaining_prefill
                else:
                    max_imgs_by_tok = max(1, rem_tok_budget // req.tokens_per_image)
                    imgs_take = min(
                        req.remaining_images, rem_vit_budget, max_imgs_by_tok
                    )
                    tok_take = min(
                        req.remaining_prefill,
                        max(rem_tok_budget, imgs_take * req.tokens_per_image),
                    )
                req.vit_done_images += imgs_take
                req.prefill_done_tokens += tok_take
                step_vit_imgs += imgs_take
                step_prefill_tokens += tok_take
                rem_vit_budget -= imgs_take
                rem_tok_budget -= tok_take
            else:
                tok_take = (
                    req.remaining_prefill
                    if chunk_size < 0
                    else min(req.remaining_prefill, rem_tok_budget)
                )
                req.prefill_done_tokens += tok_take
                step_prefill_tokens += tok_take
                rem_tok_budget -= tok_take

            if req.remaining_prefill <= 0 and req.remaining_images <= 0:
                newly_finished_prefill.append(req)
            else:
                still_waiting.append(req)

        waiting = still_waiting
        peak_vit_imgs = max(peak_vit_imgs, step_vit_imgs)

        step_ms = 0.0
        if active_decodes > 0:
            step_ms += base_decode_ms + active_decodes * decode_per_req_ms
        if step_vit_imgs > 0:
            step_ms += step_vit_imgs * vit_ms_per_img
        if step_prefill_tokens > 0:
            step_ms += (step_prefill_tokens / 1000.0) * prefill_ms_per_1k_tok
        step_ms = max(step_ms, 1.0)
        now_ms += step_ms

        for _ in range(active_decodes):
            decode_itls.append(step_ms)

        next_running: list[SimRequest] = []
        for req in running:
            req.decode_done += 1
            if req.decode_done < req.decode_steps:
                next_running.append(req)

        for req in newly_finished_prefill:
            req.first_token_ms = now_ms - req.arrival_ms
            req.decode_done = 1
            if req.decode_done < req.decode_steps:
                next_running.append(req)

        running = next_running

    vlm_ttfts = [r.first_token_ms for r in requests if r.is_vlm and r.first_token_ms]
    txt_ttfts = [
        r.first_token_ms for r in requests if (not r.is_vlm) and r.first_token_ms
    ]
    peak_vit_gib = estimate_vit_burst_gib(spec, peak_vit_imgs, raw_patches)

    return ChunkSimMetrics(
        label=label,
        chunk_size=chunk_size,
        max_vit_imgs_per_step=max_vit_imgs_per_step,
        decode_itl_p50_ms=percentile(decode_itls, 50),
        decode_itl_p99_ms=percentile(decode_itls, 99),
        vlm_ttft_p50_ms=percentile(vlm_ttfts, 50),
        vlm_ttft_p95_ms=percentile(vlm_ttfts, 95),
        text_ttft_p50_ms=percentile(txt_ttfts, 50),
        peak_vit_burst_gib=peak_vit_gib,
    )


# ---------------------------------------------------------------------------
# 5. End-to-End Workload Comparison (No-Cache vs URL-Cache vs Radix Content Hash)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WorkloadResult:
    """Quantitative comparison result for a workload under a cache mode."""

    workload: str
    mode: str
    requests: int
    total_prefix_hit_pct: float
    visual_hit_pct: float
    vit_calls_saved_pct: float
    mean_ttft_ms: float
    p95_ttft_ms: float


def _make_system_tokens(length: int = 128) -> list[int]:
    return [1000 + i for i in range(length)]


def _make_query_tokens(seed: int, length: int = 96) -> list[int]:
    rng = random.Random(seed)
    return [20000 + rng.randint(0, 50000) for _ in range(length)]


def _generate_workload(
    name: str, seed: int = 2026
) -> list[tuple[list[int], list[ImagePayload], list[int]]]:
    """Generate deterministic multimodal prompt sequences for three scenarios."""
    rng = random.Random(seed)
    sys_tok = _make_system_tokens(128)
    prompts: list[tuple[list[int], list[ImagePayload], list[int]]] = []

    if name == "multi_turn_vqa":
        # 20 sessions x 5 turns = 100 requests.
        # Turn 0 uploads 1 screenshot (1280x720 -> 1196 tokens) right after
        # system prompt; Turns 1-4 append follow-up Q&A AFTER the image.
        # 50% of follow-up turns re-send the image via rotated signed URL or base64.
        for s in range(20):
            base_cid = f"doc_session_{s}"
            dialogue_tail: list[int] = []
            for turn in range(5):
                if turn == 0 or rng.random() >= 0.50:
                    url = f"https://cdn.example.com/{base_cid}.png?sig=initial"
                else:
                    url = f"https://cdn.example.com/{base_cid}.png?sig=rot_{turn}"
                img = ImagePayload(
                    content_id=base_cid, url=url, width=1280, height=720
                )
                q = _make_query_tokens(s * 100 + turn, length=96)
                tail = list(dialogue_tail) + q
                prompts.append((sys_tok, [img], tail))
                dialogue_tail.extend(q)
                dialogue_tail.extend(
                    _make_query_tokens(s * 100 + turn + 50, length=64)
                )

    elif name == "multi_image_compare":
        # 12 product/UI catalogs x 8 requests = 96 requests.
        # Each request compares 2 shared anchor images + 1 rotating candidate image.
        # 50% of requests send anchor images as base64 data URIs with request IDs.
        for c in range(12):
            anchor1 = ImagePayload(
                content_id=f"anchor_{c}_a",
                url=f"https://img.example.com/c{c}_a.png",
                width=1024,
                height=768,
            )
            anchor2 = ImagePayload(
                content_id=f"anchor_{c}_b",
                url=f"https://img.example.com/c{c}_b.png",
                width=1024,
                height=768,
            )
            for r in range(8):
                u1 = (
                    anchor1.url
                    if r % 2 == 0
                    else f"data:image/png;base64,req_{c}_{r}_a"
                )
                u2 = (
                    anchor2.url
                    if r % 2 == 0
                    else f"data:image/png;base64,req_{c}_{r}_b"
                )
                a1 = ImagePayload(
                    content_id=anchor1.content_id,
                    url=u1,
                    width=anchor1.width,
                    height=anchor1.height,
                )
                a2 = ImagePayload(
                    content_id=anchor2.content_id,
                    url=u2,
                    width=anchor2.width,
                    height=anchor2.height,
                )
                cand = ImagePayload(
                    content_id=f"cand_{c}_{r}",
                    url=f"https://img.example.com/c{c}_cand_{r}.png",
                    width=1024,
                    height=768,
                )
                q = _make_query_tokens(5000 + c * 20 + r, length=80)
                prompts.append((sys_tok, [a1, a2, cand], q))

    elif name == "video_frame_window":
        # 10 video clips x 8 follow-up queries = 80 requests.
        # Each query passes 8 frames (640x360 -> 299 tok/frame): 6 shared prefix
        # keyframes + 2 newly sampled tail frames. 40% of turns refresh frame URLs.
        for v in range(10):
            base_frames = [
                ImagePayload(
                    content_id=f"vid_{v}_f{f}",
                    url=f"https://vid.example.com/v{v}/f{f}.jpg",
                    width=640,
                    height=360,
                )
                for f in range(6)
            ]
            for r in range(8):
                rotate = r % 5 in (1, 3)
                prefix_imgs = [
                    ImagePayload(
                        content_id=bf.content_id,
                        url=(
                            f"https://vid.example.com/v{v}/f{idx}.jpg?ts={r}"
                            if rotate
                            else bf.url
                        ),
                        width=bf.width,
                        height=bf.height,
                    )
                    for idx, bf in enumerate(base_frames)
                ]
                tail_imgs = [
                    ImagePayload(
                        content_id=f"vid_{v}_tail_{r}_{k}",
                        url=f"https://vid.example.com/v{v}/tail_{r}_{k}.jpg",
                        width=640,
                        height=360,
                    )
                    for k in range(2)
                ]
                q = _make_query_tokens(9000 + v * 20 + r, length=64)
                prompts.append((sys_tok, prefix_imgs + tail_imgs, q))
    else:
        raise ValueError(f"Unknown workload: {name}")

    return prompts


def run_workload(
    workload_name: str,
    mode: str,
    kv_capacity_tokens: int = 120_000,
    page_size: int = 16,
) -> WorkloadResult:
    """Replay a VLM workload against MultimodalRadixCache and measure TTFT."""
    prompts = _generate_workload(workload_name)
    cache = MultimodalRadixCache(
        capacity_tokens=kv_capacity_tokens,
        page_size=page_size,
        image_evict_weight=1.5,
    )

    total_tokens = 0
    total_matched = 0
    total_img_tokens = 0
    total_img_matched = 0
    total_imgs = 0
    vit_skipped_imgs = 0
    ttfts: list[float] = []

    cpu_decode_ms_per_img = 4.2
    vit_ms_per_img_base = 14.5
    prefill_ms_per_1k_tok = 9.2
    radix_lookup_overhead_ms = 0.35

    for req_idx, (sys_tok, images, tail_tok) in enumerate(prompts):
        tokens, img_positions = build_multimodal_token_ids(
            sys_tok, images, tail_tok, mode=mode, request_nonce=req_idx
        )
        match = cache.match_prefix(tokens)
        cache.inc_lock_ref(match.last_node)

        n_tok = len(tokens)
        n_img_tok = len(img_positions)
        total_tokens += n_tok
        total_matched += match.matched_tokens
        total_img_tokens += n_img_tok
        total_img_matched += match.matched_image_tokens

        cursor = len(sys_tok)
        uncached_vit_ms = 0.0
        matched_imgs_this_req = 0
        for img in images:
            total_imgs += 1
            img_end = cursor + 1 + img.visual_tokens + 1
            if mode != "no_cache" and match.matched_tokens >= img_end - 1:
                vit_skipped_imgs += 1
                matched_imgs_this_req += 1
            else:
                uncached_vit_ms += vit_ms_per_img_base * (
                    img.visual_tokens / 1196.0
                )
            cursor = img_end

        uncached_tok = max(1, n_tok - match.matched_tokens)
        if mode == "url_cache":
            cpu_ms = (len(images) - matched_imgs_this_req) * cpu_decode_ms_per_img
        else:
            # Content hashing hashes raw bytes before ViT; CPU decode still runs
            # or can be avoided only when caller passes raw image bytes hash.
            cpu_ms = len(images) * cpu_decode_ms_per_img

        prefill_ms = (uncached_tok / 1000.0) * prefill_ms_per_1k_tok
        ttft = cpu_ms + radix_lookup_overhead_ms + uncached_vit_ms + prefill_ms
        ttfts.append(ttft)

        cache.dec_lock_ref(match.last_node)
        if mode != "no_cache":
            cache.insert(tokens)

    return WorkloadResult(
        workload=workload_name,
        mode=mode,
        requests=len(prompts),
        total_prefix_hit_pct=100.0 * total_matched / max(1, total_tokens),
        visual_hit_pct=100.0 * total_img_matched / max(1, total_img_tokens),
        vit_calls_saved_pct=100.0 * vit_skipped_imgs / max(1, total_imgs),
        mean_ttft_ms=sum(ttfts) / max(1, len(ttfts)),
        p95_ttft_ms=percentile(ttfts, 95),
    )


# ---------------------------------------------------------------------------
# CLI presentation helpers
# ---------------------------------------------------------------------------


def print_radix_demo() -> None:
    print("=== Scenario 1: Multimodal RadixCache Content-Hash Demo ===")
    img_a_v1 = ImagePayload("invoice_001", "https://cdn.a/inv1.png?sig=1", 1280, 720)
    img_a_v2 = ImagePayload("invoice_001", "https://cdn.a/inv1.png?sig=2", 1280, 720)
    img_b = ImagePayload("invoice_002", "https://cdn.a/inv2.png?sig=1", 1280, 720)

    sys_tok = _make_system_tokens(128)
    q1 = _make_query_tokens(1, 64)
    q2 = _make_query_tokens(2, 64)
    q3 = _make_query_tokens(3, 64)

    cache = MultimodalRadixCache(capacity_tokens=4096, page_size=16)
    t1, _ = build_multimodal_token_ids(sys_tok, [img_a_v1], q1, "radix_content_hash")
    m1 = cache.match_prefix(t1)
    added1, n1 = cache.insert(t1)
    cache.inc_lock_ref(n1)

    t2, _ = build_multimodal_token_ids(sys_tok, [img_a_v2], q2, "radix_content_hash")
    m2 = cache.match_prefix(t2)

    t3, _ = build_multimodal_token_ids(sys_tok, [img_b], q3, "radix_content_hash")
    m3 = cache.match_prefix(t3)

    cache.dec_lock_ref(n1)
    print(
        f"Image A (1280x720) visual tokens: {img_a_v1.visual_tokens}, "
        f"pad_value: {img_a_v1.content_hash_pad_value()}"
    )
    print(
        f"Req 1 (Image A, sig=1): matched={m1.matched_tokens}, "
        f"inserted={added1}, cached_total={cache.total_cached_tokens}"
    )
    print(
        f"Req 2 (Image A, sig=2, rotated URL): matched={m2.matched_tokens} "
        f"(text={m2.matched_text_tokens}, image={m2.matched_image_tokens})"
    )
    print(
        f"Req 3 (Image B, different content): matched={m3.matched_tokens} "
        f"(text={m3.matched_text_tokens}, image={m3.matched_image_tokens})"
    )
    print()


def print_budget_table() -> None:
    print("=== Scenario 2: VLM Memory Ledger (16 images x 1920x1080 ViT Burst) ===")
    header = (
        f"{'Model':<42} | {'KV KiB/t':>8} | {'ViT Burst':>9} | "
        f"{'Rec Frac':>8} | {'KV Pool':>8} | {'KV Cap (tok)':>12} | {'GDN r(1K->6K)':>14}"
    )
    print(header)
    print("-" * len(header))
    for spec in VLM_SPECS.values():
        rep = compute_vlm_budget(spec, images_in_batch=16, resolution=(1920, 1080))
        r_str = (
            f"{rep.hybrid_state_ratio_text_1k:.2f} -> {rep.hybrid_state_ratio_vlm_6k:.2f}"
            if rep.hybrid_state_ratio_text_1k > 0
            else "N/A (Full)"
        )
        print(
            f"{rep.model_name:<42} | {rep.kv_kib_per_tok:>8.2f} | "
            f"{rep.vit_burst_gib:>7.2f} G | {rep.recommended_mem_frac:>8.2f} | "
            f"{rep.kv_pool_gib:>6.2f} G | {rep.kv_capacity_tokens:>12,} | {r_str:>14}"
        )
    print()


def print_chunk_table() -> None:
    print("=== Scenario 3: Mixed-Chunked PrefillAdder with ViT Image Budget ===")
    configs = [
        ("Unchunked (-1, no ViT cap)", -1, 16),
        ("Chunk 8192, ViT cap 4", 8192, 4),
        ("Chunk 4096, ViT cap 2 (Balanced)", 4096, 2),
        ("Chunk 2048, ViT cap 1 (ITL-first)", 2048, 1),
    ]
    header = (
        f"{'Policy':<34} | {'ITL p50':>8} | {'ITL p99':>8} | "
        f"{'VLM TTFT p50':>12} | {'VLM TTFT p95':>12} | {'Txt TTFT p50':>12} | {'Peak ViT':>9}"
    )
    print(header)
    print("-" * len(header))
    for label, cs, cap in configs:
        m = simulate_mixed_chunk_schedule(cs, cap, label)
        print(
            f"{m.label:<34} | {m.decode_itl_p50_ms:>6.1f}ms | {m.decode_itl_p99_ms:>6.1f}ms | "
            f"{m.vlm_ttft_p50_ms:>10.1f}ms | {m.vlm_ttft_p95_ms:>10.1f}ms | "
            f"{m.text_ttft_p50_ms:>10.1f}ms | {m.peak_vit_burst_gib:>7.2f} G"
        )
    print()


def print_workload_table() -> None:
    print("=== Scenario 4: End-to-End VLM Cache Comparison (120K KV Pool, page=16) ===")
    header = (
        f"{'Workload':<20} | {'Mode':<19} | {'Prefix Hit':>10} | "
        f"{'Visual Hit':>10} | {'ViT Saved':>9} | {'Mean TTFT':>10} | {'p95 TTFT':>10}"
    )
    print(header)
    print("-" * len(header))
    for wl in ("multi_turn_vqa", "multi_image_compare", "video_frame_window"):
        for mode in ("no_cache", "url_cache", "radix_content_hash"):
            r = run_workload(wl, mode)
            print(
                f"{r.workload:<20} | {r.mode:<19} | {r.total_prefix_hit_pct:>9.1f}% | "
                f"{r.visual_hit_pct:>9.1f}% | {r.vit_calls_saved_pct:>8.1f}% | "
                f"{r.mean_ttft_ms:>8.1f}ms | {r.p95_ttft_ms:>8.1f}ms"
            )
    print()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="SGL-27 Multimodal VLM RadixCache and ViT Budget Simulator"
    )
    parser.add_argument(
        "--scenario",
        choices=("all", "radix", "budget", "chunk", "workload"),
        default="all",
        help="Simulation scenario to run",
    )
    args = parser.parse_args(argv)

    if args.scenario in ("all", "radix"):
        print_radix_demo()
    if args.scenario in ("all", "budget"):
        print_budget_table()
    if args.scenario in ("all", "chunk"):
        print_chunk_table()
    if args.scenario in ("all", "workload"):
        print_workload_table()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
