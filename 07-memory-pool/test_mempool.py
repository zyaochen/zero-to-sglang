"""Unit tests for 07-memory-pool/sim_mempool.py."""
import os
import random
import subprocess
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sim_mempool


class TestHelpersAndReqToTokenPool(unittest.TestCase):
    def test_math_and_runs_helpers(self):
        self.assertEqual(sim_mempool.cdiv(0, 16), 0)
        self.assertEqual(sim_mempool.cdiv(1, 16), 1)
        self.assertEqual(sim_mempool.cdiv(16, 16), 1)
        self.assertEqual(sim_mempool.cdiv(17, 16), 2)
        self.assertEqual(sim_mempool.ceil_align(17, 16), 32)
        self.assertEqual(sim_mempool.runs([]), 0)
        self.assertEqual(sim_mempool.runs([5, 6, 7]), 1)
        self.assertEqual(sim_mempool.runs([1, 2, 5, 6, 9]), 3)
        self.assertEqual(sim_mempool.page_table([16, 17, 18, 19, 32, 33], 6, 4), [4, 8])

    def test_req_to_token_pool_lifo_generation_and_bounds(self):
        r2t = sim_mempool.ReqToTokenPool(size=4, max_context_len=128)
        self.assertEqual(r2t.nbytes(), 5 * 128 * 4)
        self.assertNotIn(0, r2t.free_slots)
        self.assertEqual(r2t.alloc_rows(0), [])

        rows = r2t.alloc_rows(2)
        self.assertEqual(rows, [3, 4])
        self.assertEqual(r2t.generation[3], 1)
        self.assertEqual(r2t.generation[4], 1)

        # Free row 4 and re-allocate 1 -> LIFO pops row 4 with generation incremented.
        r2t.free_rows([4])
        reused = r2t.alloc_rows(1)
        self.assertEqual(reused, [4])
        self.assertEqual(r2t.generation[4], 2)

        # Write pads gaps with 0 and overwrites slice.
        r2t.write(4, 3, [10, 11])
        self.assertEqual(r2t.rows[4], [0, 0, 0, 10, 11])

        # Over-requesting returns None without mutating free_slots.
        before = list(r2t.free_slots)
        self.assertIsNone(r2t.alloc_rows(10))
        self.assertEqual(r2t.free_slots, before)


class TestAllocatorsConservation(unittest.TestCase):
    def test_token_allocator_conservation_and_sort(self):
        for need_sort in (False, True):
            alloc = sim_mempool.TokenAllocator(size=100, need_sort=need_sort)
            self.assertNotIn(0, alloc.free)
            rng = random.Random(42)
            live = []
            for _ in range(200):
                if live and (alloc.available_size() < 20 or rng.random() < 0.45):
                    alloc.free_slots(live.pop(rng.randrange(len(live))))
                else:
                    n = rng.randint(1, 15)
                    got = alloc.alloc(n)
                    if got is not None:
                        self.assertEqual(len(got), n)
                        self.assertTrue(all(1 <= x <= 100 for x in got))
                        live.append(got)
                # Conservation invariant at every step.
                used = sum(len(x) for x in live)
                self.assertEqual(used + alloc.available_size(), 100)

            for slots in live:
                alloc.free_slots(slots)
            self.assertEqual(alloc.available_size(), 100)
            self.assertIsNone(alloc.alloc(101))

    def test_paged_allocator_conservation_across_page_sizes(self):
        for ps in (1, 2, 4, 16, 32, 64, 128):
            for need_sort in (False, True):
                cap = ps * 32
                alloc = sim_mempool.make_allocator(cap, ps, need_sort=need_sort)
                rng = random.Random(ps * 10 + int(need_sort))
                live = []  # list of (seq_len, slots)
                for _ in range(120):
                    if live and (alloc.available_size() < ps * 6 or rng.random() < 0.45):
                        _, slots = live.pop(rng.randrange(len(live)))
                        alloc.free_slots(slots)
                    elif live and rng.random() < 0.5:
                        idx = rng.randrange(len(live))
                        seq_len, slots = live[idx]
                        out = alloc.alloc_decode([seq_len + 1], [slots[-1]])
                        if out is not None:
                            slots.append(out[0])
                            live[idx] = (seq_len + 1, slots)
                    else:
                        n = rng.randint(1, ps * 3 + 3)
                        out = alloc.alloc_extend([0], [n], [-1])
                        if out is not None:
                            self.assertEqual(len(out), n)
                            self.assertTrue(all(s >= ps for s in out))
                            live.append((n, out))

                    # Verify total pages accounted for equals total capacity.
                    used_pages = {s // ps for _, sl in live for s in sl}
                    self.assertEqual(len(used_pages) * ps + alloc.available_size(), alloc.size)

                for _, slots in live:
                    alloc.free_slots(slots)
                self.assertEqual(alloc.available_size(), alloc.size)
                if ps > 1:
                    alloc.merge_and_sort_free()
                    self.assertEqual(sorted(alloc.free), list(range(1, alloc.num_pages + 1)))

    def test_paged_three_segment_extend_and_exact_fallback(self):
        # 6 pages of size 4 (24 slots).
        alloc = sim_mempool.PagedAllocator(size=24, page_size=4)
        # First req takes 2 tokens on page 1 -> slots [4, 5], 5 free pages remain.
        first = alloc.alloc_extend([0], [2], [-1])
        self.assertEqual(first, [4, 5])
        self.assertEqual(len(alloc.free), 5)

        # Extend from prefix=2 to seq_len=9 (needs 2 tail slots on page 1 + 1 full page + 1 tail slot = 2 new pages).
        ext = alloc.alloc_extend([2], [9], [first[-1]])
        self.assertEqual(ext[:2], [6, 7])       # segment 1: finish page 1
        self.assertEqual(ext[2:6], [8, 9, 10, 11])  # segment 2: full page 2
        self.assertEqual(ext[6:], [12])         # segment 3: partial page 3
        self.assertEqual(len(alloc.free), 3)

        # Exact fallback: extend 1 token into existing partial page -> needs 0 new pages,
        # but upper bound (1//4 + 1 + 1 = 2) <= 3; shrink free to 1 page to force exact count.
        alloc.alloc_whole(8)  # consumes 2 pages -> 1 free page left
        self.assertEqual(len(alloc.free), 1)
        # Upper bound = 1//4 + 1 + 1 = 2 > 1 -> triggers exact count (0 new pages needed) and succeeds.
        ext2 = alloc.alloc_extend([9], [10], [ext[-1]])
        self.assertTrue(alloc.last_exact)
        self.assertEqual(ext2, [13])
        self.assertEqual(len(alloc.free), 1)

    def test_paged_decode_allocates_new_page_only_on_boundary(self):
        alloc = sim_mempool.PagedAllocator(size=32, page_size=4)
        slots = alloc.alloc_extend([0], [3], [-1])
        free_before = len(alloc.free)

        # seq_next=4 fills the 4th slot of page 1 -> no new page allocated.
        d1 = alloc.alloc_decode([4], [slots[-1]])
        self.assertEqual(d1, [slots[-1] + 1])
        self.assertEqual(len(alloc.free), free_before)

        # seq_next=5 crosses boundary (5 % 4 == 1) -> allocates new page at offset 0.
        d2 = alloc.alloc_decode([5], [d1[0]])
        self.assertEqual(d2[0] % 4, 0)
        self.assertEqual(len(alloc.free), free_before - 1)


class TestPageStoreAndPool(unittest.TestCase):
    def test_page_store_alignment_across_page_sizes(self):
        for ps in (1, 4, 16, 32, 64, 128):
            store = sim_mempool.PageStore(ps)
            if ps > 1:
                # Shorter than one page inserts nothing.
                self.assertEqual(store.insert(list(range(ps - 1)), list(range(1, ps))), 0)
                self.assertEqual(store.match(list(range(ps - 1))), [])

            toks = list(range(ps * 2 + ps // 2))
            slots = list(range(ps, ps + len(toks)))
            kept = store.insert(toks, slots)
            self.assertEqual(kept, ps * 2)
            # Match full aligned prefix, and divergent sequence hits floor-aligned common prefix.
            self.assertEqual(store.match(toks), slots[:ps * 2])
            alt = toks[:ps + 1] + [999_999] * ps
            expected_hit = (ps + 1) // ps * ps
            self.assertEqual(store.match(alt), slots[:expected_hit])

    def test_pool_end_to_end_with_prefix_cache_and_conservation(self):
        for ps in (1, 4, 16, 32, 64, 128):
            # Without PageStore: all pages must return to pool on release.
            pool = sim_mempool.Pool(kv_size=ps * 16, ps=ps, max_reqs=4, max_context=ps * 8)
            r1 = sim_mempool.Req('r1', range(ps + 3))
            r2 = sim_mempool.Req('r2', range(ps * 2 + 1))
            pool.extend([r1, r2])
            pool.decode([r1, r2])
            pool.decode([r1, r2])
            pool.release(r1)
            pool.release(r2)
            self.assertEqual(pool.alloc.available_size(), pool.alloc.size)
            self.assertEqual(len(pool.r2t.free_slots), 4)

        # With PageStore (ps=4): shared 10-token prompt aligns to 8 tokens in cache.
        store = sim_mempool.PageStore(4)
        pool = sim_mempool.Pool(kv_size=64, ps=4, max_reqs=4, max_context=64, store=store)
        sysp = list(range(100, 110))
        a = sim_mempool.Req('A', sysp + [1])
        pool.extend([a])
        pool.decode([a])
        kept, freed = pool.release(a)
        self.assertEqual(kept, 12)  # 11 prompt + 1 decode = 12 -> 3 full pages
        self.assertEqual(freed, [])

        c = sim_mempool.Req('C', sysp[:9] + [99, 98])
        pool.extend([c])
        self.assertEqual(c.protected, 8)  # 9 shared tokens floor-aligned to 8

    def test_pool_oom_errors(self):
        # 1. ReqToTokenPool OOM
        p1 = sim_mempool.Pool(1024, 16, 2, 256)
        with self.assertRaisesRegex(RuntimeError, 'alloc_req_slots runs out of memory'):
            p1.extend([sim_mempool.Req(i, range(10)) for i in range(3)])

        # 2. Prefill OOM
        p2 = sim_mempool.Pool(64, 16, 8, 256)
        with self.assertRaisesRegex(RuntimeError, 'Prefill out of memory'):
            p2.extend([sim_mempool.Req(i, range(20)) for i in range(3)])

        # 3. Decode OOM
        p3 = sim_mempool.Pool(64, 16, 8, 256)
        a, b = sim_mempool.Req('a', range(32)), sim_mempool.Req('b', range(32))
        p3.extend([a, b])
        with self.assertRaisesRegex(RuntimeError, 'Decode out of memory'):
            p3.decode([a, b])

    def test_cli_walk_and_errors(self):
        res_w = subprocess.run(
            [sys.executable, os.path.join(HERE, 'sim_mempool.py'),
             '--scenario', 'walk', '--page-size', '16'],
            capture_output=True, text=True, check=True,
        )
        self.assertIn('page_size=16', res_w.stdout)

        res_e = subprocess.run(
            [sys.executable, os.path.join(HERE, 'sim_mempool.py'), '--scenario', 'errors'],
            capture_output=True, text=True, check=True,
        )
        self.assertIn('RuntimeError:', res_e.stdout)


if __name__ == '__main__':
    unittest.main()
