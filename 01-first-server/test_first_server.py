"""Unit tests for 01-first-server scripts (estimate_startup, parse_startup_log, smoke_test)."""
import http.server
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from typing import ClassVar

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import estimate_startup
import parse_startup_log
import smoke_test


class TestEstimateStartup(unittest.TestCase):
    def test_tier_boundaries(self):
        self.assertEqual(estimate_startup.tier(16 * 1024, 1), (2048, 8))
        self.assertEqual(estimate_startup.tier(24564, 1), (4096, 48))
        self.assertEqual(estimate_startup.tier(24564, 4), (4096, 160))
        self.assertEqual(estimate_startup.tier(46068, 1), (4096, 32))
        self.assertEqual(estimate_startup.tier(46068, 4), (4096, 160))
        self.assertEqual(estimate_startup.tier(81559, 1), (8192, 256))
        self.assertEqual(estimate_startup.tier(81559, 4), (8192, 512))
        self.assertEqual(estimate_startup.tier(180 * 1024, 1), (16384, 512))

    def test_capture_buckets_monotonic_and_bounded(self):
        pbs = estimate_startup.prefill_bs(8192)
        self.assertEqual(pbs, sorted(set(pbs)))
        self.assertLessEqual(pbs[-1], 8192)
        self.assertEqual(pbs[0], 4)

        for max_bs in (16, 48, 100, 256, 300, 512):
            dbs = estimate_startup.decode_bs(max_bs)
            self.assertEqual(dbs, sorted(set(dbs)))
            self.assertEqual(dbs[-1], max_bs)
            self.assertEqual(dbs[0], 1)

    def test_memory_conservation_and_kv_monotonicity(self):
        r = estimate_startup.estimate('qwen3-8b', 'h100-sxm', tp=1)
        total = r['gpu_mib'] / 1024
        self.assertAlmostEqual(r['pre_load'] + 0.6, total, places=9)
        self.assertAlmostEqual(r['after'] + r['weights'], r['pre_load'], places=9)
        self.assertAlmostEqual(r['rest'] + r['slack'], r['after'], places=9)
        self.assertEqual(r['tokens'], int(r['rest'] * estimate_startup.GiB // r['cell']))
        self.assertGreater(r['tokens'], 0)

        # Higher mem_frac strictly increases KV token capacity.
        r_hi = estimate_startup.estimate('qwen3-8b', 'h100-sxm', tp=1, mem_frac=0.90)
        r_lo = estimate_startup.estimate('qwen3-8b', 'h100-sxm', tp=1, mem_frac=0.75)
        self.assertGreater(r_hi['tokens'], r_lo['tokens'])

        # FP8 KV halves per-token cell size and roughly doubles capacity.
        r_fp8 = estimate_startup.estimate('qwen3-8b', 'h100-sxm', tp=1, kv_bytes=1)
        self.assertEqual(r_fp8['cell'] * 2, r['cell'])
        self.assertGreaterEqual(r_fp8['tokens'], r['tokens'] * 2)

    def test_max_running_clamps_decode_max_bs(self):
        r = estimate_startup.estimate('qwen3-8b', 'h100-sxm', max_running=32)
        self.assertEqual(r['max_bs'], 32)
        self.assertEqual(r['running'], 32)

    def test_tp_scaling_fits_70b_model(self):
        r1 = estimate_startup.estimate('llama3.1-70b', 'h100-sxm', tp=1)
        r4 = estimate_startup.estimate('llama3.1-70b', 'h100-sxm', tp=4)
        self.assertEqual(r1['tokens'], 0)
        self.assertLessEqual(r1['rest'], 0)
        self.assertGreater(r4['tokens'], 0)
        self.assertAlmostEqual(r4['weights'] * 4, r1['weights'], places=6)

    def test_cli_entrypoints(self):
        ok = subprocess.run(
            [sys.executable, os.path.join(HERE, 'estimate_startup.py'),
             '--model', 'qwen3-8b', '--gpu', 'h100-sxm'],
            capture_output=True, text=True, check=True,
        )
        self.assertIn('[参数推导]', ok.stdout)
        self.assertIn('max_total_num_tokens=', ok.stdout)

        oom = subprocess.run(
            [sys.executable, os.path.join(HERE, 'estimate_startup.py'),
             '--model', 'llama3.1-70b', '--gpu', 'rtx4090', '--tp', '1'],
            capture_output=True, text=True, check=True,
        )
        self.assertIn('权重放不下', oom.stdout)


class TestParseStartupLog(unittest.TestCase):
    def test_parse_sample_fixture(self):
        path = os.path.join(HERE, 'sample_startup.log')
        with open(path, encoding='utf-8') as f:
            r = parse_startup_log.parse(f.read())

        self.assertAlmostEqual(r['frac'], 0.83)
        self.assertAlmostEqual(r['pre_load'], 78.93)
        self.assertAlmostEqual(r['weight_time'], 5.31)
        self.assertAlmostEqual(r['after_load'], 63.62)
        self.assertAlmostEqual(r['weights'], 15.31)
        self.assertEqual(r['kv_tokens'], 365312.0)
        self.assertAlmostEqual(r['k_size'], 25.08)
        self.assertAlmostEqual(r['pool_end'], 13.36)
        self.assertEqual(r['prefill_graph'], (12.04, 0.41))
        self.assertEqual(r['decode_graph'], (7.86, 0.63))
        self.assertEqual(r['max_total'], 365312.0)
        self.assertEqual(r['chunk'], 8192.0)
        self.assertEqual(r['max_running'], 4096.0)
        self.assertEqual(r['context_len'], 40960.0)
        self.assertAlmostEqual(r['avail_after'], 12.17)
        self.assertTrue(r['ready'])
        self.assertEqual(len(r['prefill']), 4)
        self.assertEqual(len(r['decode']), 3)
        # Last decode line in fixture exceeds CUDA graph max_bs.
        self.assertEqual(r['decode'][-1][3], 'False')
        self.assertEqual(r['decode'][-1][5], '12')

    def test_parse_mla_and_unready_log(self):
        log_text = (
            "[2026-10-28 00:00:01 TP0] KV Cache is allocated. dtype: torch.bfloat16, "
            "#tokens: 100000, KV size: 42.50 GB\n"
            "[2026-10-28 00:00:02 TP0] max_total_num_tokens=100000, "
            "chunked_prefill_size=-1, max_running_requests=512, context_len=163840\n"
        )
        r = parse_startup_log.parse(log_text)
        self.assertEqual(r['kv_tokens'], 100000.0)
        self.assertAlmostEqual(r['kv_size_mla'], 42.50)
        self.assertEqual(r['chunk'], -1.0)
        self.assertFalse(r['ready'])
        self.assertNotIn('weights', r)
        self.assertEqual(r['prefill'], [])
        self.assertEqual(r['decode'], [])

    def test_cli_reconciliation_with_fixture(self):
        res = subprocess.run(
            [sys.executable, os.path.join(HERE, 'parse_startup_log.py'),
             os.path.join(HERE, 'sample_startup.log'),
             '--model', 'qwen3-8b', '--gpu', 'h100-sxm'],
            capture_output=True, text=True, check=True,
        )
        self.assertIn('[启动阶段]', res.stdout)
        self.assertIn('[运行期]', res.stdout)
        self.assertIn('[对账]', res.stdout)
        self.assertIn('max_total_num_tokens 预测', res.stdout)

    def test_cli_handles_partial_temp_log(self):
        with tempfile.NamedTemporaryFile('w', suffix='.log', delete=False, encoding='utf-8') as tf:
            tf.write('Load weight begin. avail mem=40.00 GB\n')
            path = tf.name
        try:
            res = subprocess.run(
                [sys.executable, os.path.join(HERE, 'parse_startup_log.py'), path],
                capture_output=True, text=True, check=True,
            )
            self.assertIn('40.00 GB', res.stdout)
            self.assertIn('未找到', res.stdout)
        finally:
            os.unlink(path)


class _MockSGLangHandler(http.server.BaseHTTPRequestHandler):
    ready_status: ClassVar[int] = 200
    seen_auth: ClassVar[list[str]] = []

    def log_message(self, format, *args):
        return

    def _send_json(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_sse(self, events):
        self.send_response(200)
        self.send_header('Content-Type', 'text/event-stream')
        self.end_headers()
        for ev in events:
            line = f'data: {json.dumps(ev)}\n\n'.encode()
            self.wfile.write(line)
        self.wfile.write(b'data: [DONE]\n\n')
        self.wfile.flush()

    def do_GET(self):
        auth = self.headers.get('Authorization')
        if auth:
            self.seen_auth.append(auth)
        if self.path == '/ready':
            self.send_response(self.ready_status)
            self.end_headers()
            self.wfile.write(b'ok' if self.ready_status == 200 else b'not ready')
        elif self.path == '/health':
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'ok')
        elif self.path == '/v1/models':
            self._send_json(200, {'data': [{'id': 'mock-qwen3-8b'}]})
        elif self.path == '/model_info':
            self._send_json(200, {
                'is_generation': True,
                'reasoning_parser': 'qwen3',
                'tool_call_parser': 'qwen',
            })
        else:
            self._send_json(404, {'error': 'not found'})

    def do_POST(self):
        length = int(self.headers.get('Content-Length', '0'))
        body = json.loads(self.rfile.read(length).decode('utf-8')) if length else {}
        if self.path == '/v1/chat/completions':
            if body.get('stream'):
                self._send_sse([
                    {'choices': [{'delta': {'content': '1 '}}]},
                    {'choices': [{'delta': {'content': '2 '}}]},
                    {'choices': [{'delta': {'content': '3'}}],
                     'usage': {'completion_tokens': 3}},
                ])
            else:
                self._send_json(200, {
                    'choices': [{
                        'finish_reason': 'stop',
                        'message': {
                            'reasoning_content': 'brief thought',
                            'content': 'KV cache stores keys and values.',
                        },
                    }],
                    'usage': {'prompt_tokens': 12, 'completion_tokens': 8},
                })
        elif self.path == '/generate':
            if body.get('stream'):
                self._send_sse([
                    {'text': ' Paris'},
                    {'text': ' Paris.'},
                ])
            else:
                self._send_json(200, {
                    'text': ' Paris.',
                    'meta_info': {
                        'finish_reason': {'type': 'stop'},
                        'prompt_tokens': 6,
                        'cached_tokens': 4,
                        'e2e_latency': 0.012,
                        'output_token_logprobs': [[-0.01, 1234, ' Paris']],
                    },
                })
        else:
            self._send_json(404, {'error': 'not found'})


class TestSmokeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), _MockSGLangHandler)
        cls.port = cls.server.server_address[1]
        cls.base = f'http://127.0.0.1:{cls.port}'
        cls.thread = threading.Thread(
            target=cls.server.serve_forever, kwargs={'poll_interval': 0.02}, daemon=True,
        )
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=2)

    def setUp(self):
        _MockSGLangHandler.ready_status = 200
        _MockSGLangHandler.seen_auth.clear()

    def test_client_methods_and_auth_header(self):
        c = smoke_test.Client(self.base + '/', api_key='sk-local-test', timeout=5)
        status, text = c.get('/ready')
        self.assertEqual((status, text), (200, 'ok'))
        self.assertIn('Bearer sk-local-test', _MockSGLangHandler.seen_auth)

        status_404, _ = c.get('/does-not-exist')
        self.assertEqual(status_404, 404)

        events = list(c.sse('/generate', {'text': 'hi', 'stream': True}))
        self.assertEqual([ev['text'] for _, ev in events], [' Paris', ' Paris.'])

    def test_cli_smoke_pass(self):
        res = subprocess.run(
            [sys.executable, os.path.join(HERE, 'smoke_test.py'),
             '--base', self.base, '--api-key', 'sk-test'],
            capture_output=True, text=True, check=True,
        )
        self.assertEqual(res.stdout.count('OK'), 6)
        self.assertIn('累计文本=True', res.stdout)
        self.assertIn('mock-qwen3-8b', res.stdout)

    def test_cli_smoke_fails_when_not_ready(self):
        _MockSGLangHandler.ready_status = 503
        res = subprocess.run(
            [sys.executable, os.path.join(HERE, 'smoke_test.py'), '--base', self.base],
            capture_output=True, text=True, check=False,
        )
        self.assertNotEqual(res.returncode, 0)
        self.assertIn('FAIL', res.stdout)


if __name__ == '__main__':
    unittest.main()
