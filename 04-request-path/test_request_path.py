"""Unit tests for 04-request-path scripts (incr_detok and sim_three_procs)."""
import os
import queue
import random
import subprocess
import sys
import threading
import time
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import incr_detok
import sim_three_procs


class TestIncrDetok(unittest.TestCase):
    def test_ascii_commits_every_step(self):
        st = incr_detok.DecodeStatus(sim_three_procs.encode_text("Q: "))
        out = sim_three_procs.encode_text("Hi!")
        streamed = ""
        for tok in out:
            emitted, committed, _ = st.feed([tok])
            self.assertTrue(committed)
            self.assertNotIn("�", emitted)
            streamed += emitted
        self.assertEqual(streamed, "Hi!")

    def test_cjk_multibyte_commit_boundaries(self):
        prompt = sim_three_procs.encode_text("问题: ")
        target = "Hello 世界推理"
        out = sim_three_procs.encode_text(target)
        st = incr_detok.DecodeStatus(prompt)

        trace = []
        streamed = ""
        for idx, tok in enumerate(out):
            emitted, committed, _ = st.feed([tok], finished=(idx + 1 == len(out)))
            self.assertNotIn("�", emitted)
            trace.append((emitted, committed))
            streamed += emitted

        self.assertEqual(streamed, target)
        # 'Hello ' = 6 ASCII bytes, then '世' = 3 UTF-8 bytes at indices 6, 7, 8.
        self.assertEqual(trace[6], ("", False))
        self.assertEqual(trace[7], ("", False))
        self.assertEqual(trace[8], ("世", True))
        # '界' at indices 9, 10, 11.
        self.assertEqual(trace[9], ("", False))
        self.assertEqual(trace[10], ("", False))
        self.assertEqual(trace[11], ("界", True))

    def test_printable_prefix_emitted_without_duplication(self):
        st = incr_detok.DecodeStatus(sim_three_procs.encode_text("P "))
        cjk_bytes = sim_three_procs.encode_text("世")
        # Feed "abc " + first byte of '世' in one batch.
        chunk1 = sim_three_procs.encode_text("abc ") + cjk_bytes[:1]
        e1, c1, _ = st.feed(chunk1)
        self.assertEqual(e1, "abc ")
        self.assertFalse(c1)
        # Feed remaining 2 bytes of '世': must emit only '世', never duplicate 'abc '.
        e2, c2, _ = st.feed(cjk_bytes[1:], finished=True)
        self.assertEqual(e2, "世")
        self.assertTrue(c2)

    def test_cli_runs_cleanly(self):
        res = subprocess.run(
            [sys.executable, os.path.join(HERE, "incr_detok.py")],
            capture_output=True, text=True, check=True,
        )
        self.assertIn("Hello 世界", res.stdout)
        self.assertIn("一致", res.stdout)


class TestThreeProcsHelpers(unittest.TestCase):
    def test_encode_decode_and_cjk_helpers(self):
        text = "Alpha 推理 Beta"
        ids = sim_three_procs.encode_text(text)
        self.assertEqual(sim_three_procs.decode_ids(ids), text)
        self.assertTrue(any(i & sim_three_procs.FRAG_BIT for i in ids))
        self.assertTrue(sim_three_procs.is_chinese_char(ord("推")))
        self.assertFalse(sim_three_procs.is_chinese_char(ord("A")))

    def test_find_printable_text(self):
        self.assertEqual(sim_three_procs.find_printable_text("line\n"), "line\n")
        self.assertEqual(sim_three_procs.find_printable_text("ab推"), "ab推")
        self.assertEqual(sim_three_procs.find_printable_text("ab推�"), "ab推")
        self.assertEqual(sim_three_procs.find_printable_text("hello wor"), "hello ")
        self.assertEqual(sim_three_procs.find_printable_text("nospace"), "")

    def test_limited_capacity_dict_evicts_oldest(self):
        d = sim_three_procs.LimitedCapacityDict(2)
        d["a"] = 1
        d["b"] = 2
        d["c"] = 3
        self.assertNotIn("a", d)
        self.assertEqual(list(d.keys()), ["b", "c"])

    def test_make_plan_deterministic_and_bounded(self):
        p1 = sim_three_procs.make_plan(random.Random(123), 30)
        p2 = sim_three_procs.make_plan(random.Random(123), 30)
        self.assertEqual(p1, p2)
        self.assertEqual(len(p1), 30)


class TestThreeProcsPipeline(unittest.TestCase):
    def _collect_until_done(self, tok_q, expected_rids, timeout=2.0):
        texts = {rid: "" for rid in expected_rids}
        done = set()
        chunks = {rid: 0 for rid in expected_rids}
        deadline = time.monotonic() + timeout
        while done != set(expected_rids) and time.monotonic() < deadline:
            try:
                out = tok_q.get(timeout=0.05)
            except queue.Empty:
                continue
            for rid, text, fin in zip(out.rids, out.texts, out.finished):
                texts.setdefault(rid, "")
                chunks[rid] = chunks.get(rid, 0) + 1
                texts[rid] += text
                if fin:
                    done.add(rid)
        return texts, done, chunks

    def test_normal_completion_stream_and_nonstream(self):
        sched_q, detok_q, tok_q = queue.Queue(), queue.Queue(), queue.Queue()
        with (
            mock.patch.object(sim_three_procs, "PREFILL_MS", 0.0),
            mock.patch.object(sim_three_procs, "DECODE_MS", 0.0),
            mock.patch.object(sim_three_procs, "DETOK_MS", 0.0),
        ):
            t_sched = threading.Thread(
                target=sim_three_procs.scheduler_proc,
                args=(sched_q, detok_q, 10), daemon=True,
            )
            t_detok = threading.Thread(
                target=sim_three_procs.detokenizer_proc,
                args=(detok_q, tok_q, 64), daemon=True,
            )
            t_sched.start()
            t_detok.start()

            plan_stream = sim_three_procs.encode_text("Stream 推理 OK")
            plan_nonstream = sim_three_procs.encode_text("Batch 0123456789 end")
            sched_q.put(sim_three_procs.TokenizedReq(
                "r-stream", sim_three_procs.encode_text("P1 "), plan_stream,
                stream=True, stream_interval=1, stop=None,
            ))
            sched_q.put(sim_three_procs.TokenizedReq(
                "r-nonstream", sim_three_procs.encode_text("P2 "), plan_nonstream,
                stream=False, stream_interval=1, stop=None,
            ))

            texts, done, chunks = self._collect_until_done(tok_q, ["r-stream", "r-nonstream"])
            self.assertEqual(done, {"r-stream", "r-nonstream"})
            self.assertEqual(texts["r-stream"], "Stream 推理 OK")
            self.assertEqual(texts["r-nonstream"], "Batch 0123456789 end")
            # Non-stream only flushes at force_interval=10 and finish (len=20 -> 2 chunks).
            self.assertEqual(chunks["r-nonstream"], 2)
            self.assertGreater(chunks["r-stream"], chunks["r-nonstream"])

    def test_abort_removes_request_without_blocking_peers(self):
        sched_q, detok_q, tok_q = queue.Queue(), queue.Queue(), queue.Queue()
        with (
            mock.patch.object(sim_three_procs, "PREFILL_MS", 0.0),
            mock.patch.object(sim_three_procs, "DECODE_MS", 0.0),
            mock.patch.object(sim_three_procs, "DETOK_MS", 0.0),
        ):
            # Enqueue request + immediate AbortReq before scheduler starts so abort is deterministic.
            sched_q.put(sim_three_procs.TokenizedReq(
                "r-aborted", sim_three_procs.encode_text("P "),
                sim_three_procs.encode_text("should never finish"),
                stream=True, stream_interval=1, stop=None,
            ))
            sched_q.put(sim_three_procs.AbortReq("r-aborted"))
            sched_q.put(sim_three_procs.TokenizedReq(
                "r-keep", sim_three_procs.encode_text("P "),
                sim_three_procs.encode_text("kept 请求"),
                stream=True, stream_interval=1, stop=None,
            ))

            t_sched = threading.Thread(
                target=sim_three_procs.scheduler_proc,
                args=(sched_q, detok_q, 50), daemon=True,
            )
            t_detok = threading.Thread(
                target=sim_three_procs.detokenizer_proc,
                args=(detok_q, tok_q, 64), daemon=True,
            )
            t_sched.start()
            t_detok.start()

            texts, done, _ = self._collect_until_done(tok_q, ["r-keep"])
            self.assertEqual(done, {"r-keep"})
            self.assertEqual(texts["r-keep"], "kept 请求")
            self.assertNotIn("r-aborted", texts)

    def test_detokenizer_eviction_raises_issue_2812(self):
        detok_q, tok_q = queue.Queue(), queue.Queue()
        batch = sim_three_procs.BatchTokenIDOutput(
            rids=["r1", "r2"],
            decode_ids=[sim_three_procs.encode_text("ab"), sim_three_procs.encode_text("cd")],
            read_offsets=[1, 1],
            finished=[False, False],
        )
        detok_q.put(batch)
        with (
            mock.patch.object(sim_three_procs, "DETOK_MS", 0.0),
            self.assertRaises(RuntimeError) as ctx,
        ):
            sim_three_procs.detokenizer_proc(detok_q, tok_q, max_states=1)
        self.assertIn("issue #2812", str(ctx.exception))

    def test_cli_end_to_end_fast(self):
        res = subprocess.run(
            [sys.executable, os.path.join(HERE, "sim_three_procs.py"),
             "--requests", "3", "--max-new", "15", "--nonstream", "1", "--seed", "7"],
            capture_output=True, text=True, check=True,
        )
        self.assertIn("req-000", res.stdout)
        self.assertIn("req-002", res.stdout)
        self.assertIn("全部完成用时", res.stdout)


if __name__ == "__main__":
    unittest.main()
