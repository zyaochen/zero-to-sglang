"""Unit tests for 05-scheduler/sim_scheduler.py."""
import math
import os
import random
import subprocess
import sys
import types
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sim_scheduler


def _make_args(**overrides):
    defaults = {
        'model': 'qwen3-8b',
        'gpu': 'h100-sxm',
        'max_total_tokens': 20_000,
        'chunked_prefill_size': 4096,
        'max_prefill_tokens': 16384,
        'max_running_requests': None,
        'schedule_policy': 'fcfs',
        'schedule_conservativeness': 1.0,
        'enable_priority_scheduling': False,
        'disable_priority_preemption': False,
        'priority_scheduling_preemption_threshold': 10,
        'log': False,
        'log_head': 0,
    }
    defaults.update(overrides)
    return types.SimpleNamespace(**defaults)


class TestRadixAndPool(unittest.TestCase):
    def _setup(self, cap=100):
        pool = sim_scheduler.Pool(cap)
        tree = sim_scheduler.Radix(pool)
        pool.tree = tree
        return pool, tree

    def test_insert_match_split_and_lock(self):
        _pool, tree = self._setup(100)
        n1, added1 = tree.insert((1, 2, 3, 4, 5))
        self.assertEqual(added1, 5)
        self.assertEqual((tree.evictable, tree.protected, tree.size), (5, 0, 5))

        # Prefix split on partial match.
        matched, split_node = tree.match((1, 2, 9))
        self.assertEqual(matched, 2)
        self.assertEqual(split_node.key, (1, 2))
        self.assertEqual(tree.size, 5)

        # Nested locks move tokens from evictable to protected until count reaches 0.
        tree.lock_node(n1)
        tree.lock_node(n1)
        self.assertEqual((tree.evictable, tree.protected), (0, 5))
        tree.unlock_node(n1)
        self.assertEqual((tree.evictable, tree.protected), (0, 5))
        tree.unlock_node(n1)
        self.assertEqual((tree.evictable, tree.protected), (5, 0))

    def test_evict_lru_skips_locked_and_cascades(self):
        pool, tree = self._setup(20)
        n_old, _ = tree.insert((1, 2, 3))
        n_child, _ = tree.insert((1, 2, 3, 4, 5))
        n_locked, _ = tree.insert((9, 8))
        pool.free -= 7
        tree.lock_node(n_locked)

        # Only unlocked branch (5 tokens total) can be evicted; parent cascades when child removed.
        freed = tree.evict(10)
        self.assertEqual(freed, 5)
        self.assertEqual(tree.protected, 2)
        self.assertEqual(tree.evictable, 0)
        self.assertEqual(pool.free, 18)
        self.assertIsNotNone(n_old)
        self.assertIsNotNone(n_child)

    def test_pool_alloc_triggers_eviction_and_oom(self):
        pool, tree = self._setup(10)
        tree.insert((1, 2, 3, 4))
        pool.free = 2
        # Request 5 tokens -> must evict 3+ tokens from tree (actually evicts leaf of 4).
        pool.alloc(5)
        self.assertEqual(pool.free, 1)
        self.assertEqual(tree.evictable, 0)

        with self.assertRaises(RuntimeError):
            pool.alloc(5)

    def test_dfs_weight_order_prefers_heavier_subtree(self):
        _, tree = self._setup(100)
        na, _ = tree.insert((1, 2))
        nb, _ = tree.insert((3, 4))
        # 1 request on branch A, 3 requests on branch B -> B must precede A.
        order = sim_scheduler.dfs_weight_order(tree.root, [na, nb, nb, nb])
        self.assertEqual(order[:3], [1, 2, 3])
        self.assertEqual(order[3], 0)


class TestPrefillAdder(unittest.TestCase):
    def test_chunk_truncation_and_no_token_guard(self):
        a = _make_args(max_total_tokens=200, chunked_prefill_size=50, max_prefill_tokens=100)
        srv = sim_scheduler.Server(a.model, a.gpu)
        s = sim_scheduler.Scheduler(a, srv)

        r_big = sim_scheduler.Req(0, list(range(120)), max_new=10, target=10)
        r_big.prefix_len, r_big.node = s.match(r_big)
        ad = sim_scheduler.Adder(s, [], s.ratio)
        state = ad.add_one_req(r_big)
        self.assertEqual(state, sim_scheduler.OTHER)
        self.assertIs(ad.new_chunked, r_big)
        self.assertEqual(r_big.extend_end, 50)

        # Request larger than remaining_total gets NO_TOKEN.
        r_huge = sim_scheduler.Req(1, list(range(250)), max_new=10, target=10)
        r_huge.prefix_len, r_huge.node = s.match(r_huge)
        ad2 = sim_scheduler.Adder(s, [], s.ratio)
        self.assertEqual(ad2.add_one_req(r_huge), sim_scheduler.NO_TOKEN)
        self.assertEqual(ad2.can_run, [])


class TestSchedulerPoliciesAndMemory(unittest.TestCase):
    def test_queue_policies_and_lpm_hit_advantage(self):
        # Interleaved shared-prefix workload under tight KV cache: cache-aware policies beat FCFS.
        hits = {}
        for pol in ('fcfs', 'lpm', 'dfs-weight'):
            a = _make_args(max_total_tokens=4000, chunked_prefill_size=1024, schedule_policy=pol)
            reqs = sim_scheduler.make_shared(
                num=48, groups=8, prefix_len=512, suffix_len=64, out=32, clumped=False, seed=0,
            )
            s = sim_scheduler.simulate(a, reqs)
            m = sim_scheduler.summary(s, reqs)
            hits[pol] = m['hit']
            self.assertEqual(m['done'], 48)
            # Conservation: no leaked tokens when idle.
            self.assertEqual(s.tree.protected, 0)
            self.assertEqual(s.pool.free + s.tree.evictable, s.cap)
            self.assertTrue(all(r.owned == 0 for r in reqs))

        self.assertGreater(hits['lpm'], hits['fcfs'])
        self.assertGreater(hits['dfs-weight'], hits['fcfs'])

        # Clumped arrivals: LPM in-batch prefix deduplication beats FCFS even when cache is ample.
        clumped_hits = {}
        for pol in ('fcfs', 'lpm'):
            a = _make_args(max_total_tokens=16_000, chunked_prefill_size=4096, schedule_policy=pol)
            reqs = sim_scheduler.make_shared(
                num=48, groups=8, prefix_len=512, suffix_len=64, out=32, clumped=True, seed=0,
            )
            s = sim_scheduler.simulate(a, reqs)
            clumped_hits[pol] = sim_scheduler.summary(s, reqs)['hit']
        self.assertGreater(clumped_hits['lpm'], clumped_hits['fcfs'])

    def test_lof_orders_by_max_new_and_lpm_degrades_over_128(self):
        a = _make_args(schedule_policy='lof')
        s = sim_scheduler.Scheduler(a, sim_scheduler.Server(a.model, a.gpu))
        for i, mn in enumerate((10, 100, 50)):
            s.enqueue(sim_scheduler.Req(i, [1, 2, 3], max_new=mn, target=mn))
        s.calc_priority()
        self.assertEqual([r.max_new for r in s.waiting], [100, 50, 10])

        # Over 128 queued requests, LPM falls back to FCFS order without reordering.
        a2 = _make_args(schedule_policy='lpm')
        s2 = sim_scheduler.Scheduler(a2, sim_scheduler.Server(a2.model, a2.gpu))
        s2.tree.insert(tuple(range(64)))
        n_q = sim_scheduler.WAITING_QUEUE_PREFIX_MATCH_MAX + 5
        for i in range(n_q):
            prompt = list(range(64)) + [1000 + i] if i == n_q - 1 else [5000 + i] * 64
            s2.enqueue(sim_scheduler.Req(i, prompt, max_new=8, target=8))
        s2.calc_priority()
        self.assertEqual([r.rid for r in s2.waiting], list(range(n_q)))

    def test_retract_under_tight_memory_and_conservation(self):
        a = _make_args(
            max_total_tokens=12_000,
            chunked_prefill_size=4096,
            schedule_conservativeness=0.25,
        )
        reqs = sim_scheduler.make_random(num=40, inp=256, out=512, ratio=0.8, rate=math.inf, seed=1)
        s = sim_scheduler.simulate(a, reqs)
        m = sim_scheduler.summary(s, reqs)
        self.assertGreater(m['retract_events'], 0)
        self.assertGreater(m['retracted'], 0)
        self.assertGreater(m['reproc'], 0)
        self.assertEqual(m['done'] + m['aborted'], 40)
        # Strict KV pool conservation after completion.
        self.assertEqual(s.tree.protected, 0)
        self.assertEqual(s.pool.free + s.tree.evictable, s.cap)

    def test_retract_victim_selection_and_oom_abort(self):
        a = _make_args(max_total_tokens=200)
        s = sim_scheduler.Scheduler(a, sim_scheduler.Server(a.model, a.gpu))
        r_short = sim_scheduler.Req(0, [1] * 20, max_new=50, target=50)
        r_long = sim_scheduler.Req(1, [2] * 40, max_new=50, target=50)
        r_prog = sim_scheduler.Req(2, [3] * 30, max_new=50, target=50)
        r_short.out, r_long.out, r_prog.out = 2, 2, 10
        r_short.owned, r_long.owned, r_prog.owned = 20, 40, 30
        s.running = [r_short, r_long, r_prog]
        s.pool.free = 0  # Force retract on update_running_batch.
        s.update_running_batch()
        # Tie on out=2 breaks by longest prompt first -> r_long retracted first.
        self.assertEqual(r_long.retractions, 1)
        self.assertIn(r_long, s.waiting)
        self.assertIn(r_prog, s.running)

        # Single remaining request that still cannot get 1 token is aborted.
        s2 = sim_scheduler.Scheduler(_make_args(max_total_tokens=10), sim_scheduler.Server(a.model, a.gpu))
        r_only = sim_scheduler.Req(9, [7] * 10, max_new=20, target=20)
        r_only.owned = 0
        s2.running = [r_only]
        s2.pool.free = 0
        s2.update_running_batch()
        self.assertTrue(r_only.aborted)
        self.assertEqual(s2.stats['aborted'], 1)
        self.assertEqual(s2.running, [])

    def test_priority_preemption_reduces_vip_ttft(self):
        def run_case(disable_preempt, threshold=10, vip_prio=100):
            a = _make_args(
                max_total_tokens=80_000,
                max_running_requests=4,
                enable_priority_scheduling=True,
                disable_priority_preemption=disable_preempt,
                priority_scheduling_preemption_threshold=threshold,
            )
            reqs = sim_scheduler.make_random(4, 1024, 512, 1.0, math.inf, seed=0)
            for r in reqs:
                r.priority = 0
            vip = sim_scheduler.Req(
                4, [random.Random(5).randrange(1, 9_000_000) for _ in range(256)],
                max_new=32, target=32, arr=0.3, priority=vip_prio,
            )
            reqs.append(vip)
            s = sim_scheduler.simulate(a, reqs)
            return s, vip

        s_no, vip_no = run_case(disable_preempt=True)
        s_yes, vip_yes = run_case(disable_preempt=False)
        self.assertEqual(s_no.stats['preempted'], 0)
        self.assertGreater(s_yes.stats['preempted'], 0)
        self.assertLess(vip_yes.ttft, vip_no.ttft)

        # Priority gap <= threshold must NOT preempt.
        s_tie, _ = run_case(disable_preempt=False, threshold=100, vip_prio=50)
        self.assertEqual(s_tie.stats['preempted'], 0)

    def test_cli_priority_scenario(self):
        res = subprocess.run(
            [sys.executable, os.path.join(HERE, 'sim_scheduler.py'), '--scenario', 'priority'],
            capture_output=True, text=True, check=True,
        )
        self.assertIn('关闭抢占', res.stdout)
        self.assertIn('打开抢占', res.stdout)
        self.assertIn('Preempt req', res.stdout)


if __name__ == '__main__':
    unittest.main()
