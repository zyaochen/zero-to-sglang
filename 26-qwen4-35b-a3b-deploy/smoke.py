"""SGL-26 冒烟脚本：检查 Qwen4-35B-A3B 的关思考（reasoning_effort='off'）、思考分流与 XML 工具调用。

只用标准库。用法：
  python3 smoke.py --url http://127.0.0.1:30000
"""
import argparse
import json
import sys
import urllib.request

WEATHER = {
    'type': 'function',
    'function': {
        'name': 'get_weather',
        'description': '查询某个城市当前的天气',
        'strict': True,
        'parameters': {
            'type': 'object',
            'properties': {'city': {'type': 'string'}},
            'required': ['city'],
            'additionalProperties': False,
        },
    },
}
RAW_MARKERS = ('<think>', '</think>', '<tool_call>', '<function=')


def call(url, path, body=None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url + path, data=data, headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=900) as f:
        return json.load(f)


def chat(url, model, messages, **kw):
    body = dict(model=model, messages=messages, max_tokens=256, temperature=0.7, top_p=0.8, top_k=20)
    body.update(kw)
    return call(url, '/v1/chat/completions', body)['choices'][0]['message']


def raw(text):
    return [m for m in RAW_MARKERS if m in (text or '')]


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--url', default='http://127.0.0.1:30000')
    a = p.parse_args(argv)
    model = call(a.url, '/v1/models')['data'][0]['id']
    print('模型：', model)
    ok = True
    q = [{'role': 'user', 'content': '17*19 等于多少？只回答数字。'}]

    # 1. 关思考：reasoning_effort='off'（SGLang 同样接受 'none'）
    m = chat(a.url, model, q, reasoning_effort='off', presence_penalty=1.5)
    text = m.get('content') or ''
    print('关思考：', text.strip()[:80], '| reasoning_content', '空' if not m.get('reasoning_content') else '非空')
    ok &= '323' in text and not m.get('reasoning_content')

    # 2. 开思考（默认 reasoning_effort='high'）：思考内容进 reasoning_content，不泄漏 </think>
    m = chat(a.url, model, q, max_tokens=4096, reasoning_effort='high', temperature=1.0, top_p=0.95)
    text, rc = m.get('content') or '', m.get('reasoning_content') or ''
    print('开思考：', text.strip()[:80], f'| reasoning_content {len(rc)} 字')
    ok &= '323' in text and not raw(text)

    # 3. 工具调用（Qwen4 原生 XML 格式，须 --tool-call-parser auto/qwen4）
    m = chat(a.url, model, [{'role': 'user', 'content': '北京现在天气怎么样？'}], tools=[WEATHER], reasoning_effort='off')
    names = [c['function']['name'] for c in (m.get('tool_calls') or [])]
    print('工具调用：', names or '无')
    ok &= 'get_weather' in names and not raw(m.get('content'))

    print('通过' if ok else '未通过')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
