"""Unit tests for tools/check_style.py."""

import unittest

import check_style


def rules(text: str) -> list[str]:
    return [rule_id for rule_id, _, _ in check_style.check_text(text)]


class CheckStyleTests(unittest.TestCase):
    def test_line_1_h1_is_immutable_and_ignored(self):
        md = "# ZTL-01｜数学｜为什么 · 这不是→问题？\n\n正文写完整句子。\n"
        self.assertEqual(rules(md), [])

    def test_fenced_code_pre_and_display_math_are_masked(self):
        md = (
            "# Title\n\n"
            "```python\n"
            "# 契约 兜底 护栏 `BF16` 10 万 token A → B 并非如此\n"
            "```\n\n"
            "<pre>\n"
            "门禁 闭环 10 万 token →\n"
            "</pre>\n\n"
            "$$\n"
            "A \\to B \\quad \\text{并非} \\cdot x\n"
            "$$\n\n"
            "行内公式 $`a \\to b + c · d`$ 和图片 ![喂满→闭环](assets/01/fig-01.svg) 均被忽略。\n"
        )
        self.assertEqual(rules(md), [])

    def test_s01_raw_html_bold_and_cjk_collision(self):
        self.assertIn("S01_RAW_HTML_BOLD", rules("# T\n\n这是 <b>粗体</b> 文本。\n"))
        self.assertIn("S01_RAW_HTML_BOLD", rules("# T\n\n这是**中文。**紧跟中文。\n"))
        self.assertIn("S01_RAW_HTML_BOLD", rules("# T\n\n这是中文**「词」**测试。\n"))
        self.assertEqual(rules("# T\n\n这是**中文**。紧跟中文。\n"), [])

    def test_s02_internal_leak_vs_normal_byte(self):
        self.assertIn("S02_INTERNAL_LEAK", rules("# T\n\n残留 @@/W@@ 标记。\n"))
        self.assertIn("S02_INTERNAL_LEAK", rules("# T\n\n对应字节内部的配额。\n"))
        self.assertIn("S02_INTERNAL_LEAK", rules("# T\n\n基于字节治理实践的约定。\n"))
        self.assertIn("S02_INTERNAL_LEAK", rules("# T\n\n参考 refs.json 和 spec/facts/03.md。\n"))
        self.assertIn("S02_INTERNAL_LEAK", rules("# T\n\n路径 /Users/alice/work。\n"))
        # Normal "字节" (byte) and public paper affiliations / generic LAN must pass.
        self.assertEqual(rules("# T\n\n每个参数占 2 字节，家用内网 RPC 与字节跳动公开论文。\n"), [])

    def test_s03_revlog_vs_sre_changelog(self):
        self.assertIn("S03_REVLOG", rules("# T\n\n## 修订记录\n"))
        self.assertIn("S03_REVLOG", rules("# T\n\n### 5.4 诚实清单与修订记录\n"))
        self.assertEqual(rules("# T\n\n### 线上变更记录审计\n"), [])

    def test_s04_jargon_and_context_exemptions(self):
        for term in ("契约", "夹具", "兜底", "护栏", "体感", "抓手", "三件套", "喂满", "打满", "瘦身", "失忆症"):
            self.assertIn("S04_JARGON", rules(f"# T\n\n这里用了{term}。\n"), term)
        # Buzzword 闭环/门禁/落地 fail.
        self.assertIn("S04_JARGON", rules("# T\n\n形成完整闭环。\n"))
        self.assertIn("S04_JARGON", rules("# T\n\n统计门禁的威力。\n"))
        self.assertIn("S04_JARGON", rules("# T\n\n方案如何落地。\n"))
        # Technical 闭环压测 / CI 门禁 / HBM 不落地 pass.
        self.assertEqual(rules("# T\n\n闭环压测和开环压测口径不同。\n"), [])
        self.assertEqual(rules("# T\n\nCI 门禁与发布门禁自动运行。\n"), [])
        self.assertEqual(rules("# T\n\n中间矩阵不落地到 HBM，直接在 SRAM 计算。\n"), [])
        # Series core theme 账本 passes.
        self.assertEqual(rules("# T\n\n先算清显存账本再调并发。\n"), [])

    def test_s05_defensive_phrasing(self):
        for text in (
            "# T\n\n事实并非如此。\n",
            "# T\n\n高吞吐不代表低延迟。\n",
            "# T\n\n这不能证明模型变强。\n",
            "# T\n\n结果不一定稳定。\n",
            "# T\n\n问题不是算力不足，而是带宽受限。\n",
            "# T\n\n看似很快，实则丢包。\n",
        ):
            self.assertIn("S05_DEFENSIVE", rules(text), text)

    def test_s06_wan_token(self):
        self.assertIn("S06_WAN_TOKEN", rules("# T\n\n窗口达到 12.8 万 token。\n"))
        self.assertIn("S06_WAN_TOKEN", rules("# T\n\n词表规模为 24.8 万词表。\n"))
        self.assertEqual(rules("# T\n\n窗口达到 128k token，价格为 $2/百万 token。\n"), [])

    def test_s07_s08_headings(self):
        self.assertIn("S07_HEADING_DOT", rules("# T\n\n## 导读 · 先给结论\n"))
        self.assertIn("S07_HEADING_DOT", rules("# T\n\n# 第 1 章 · 问题：显存\n"))
        self.assertIn("S08_HEADING_ORAL", rules("# T\n\n## 为什么显存不够？\n"))
        self.assertIn("S08_HEADING_ORAL", rules("# T\n\n### 怎么衡量吞吐\n"))
        self.assertEqual(rules("# T\n\n## 导读：先给结论\n\n### 显存占用与吞吐权衡\n"), [])

    def test_s09_s10_s11_punctuation_chaining(self):
        self.assertIn("S09_PROSE_ARROW", rules("# T\n\n请求 → 调度 → 执行。\n"))
        self.assertIn("S10_CJK_SLASH", rules("# T\n\n支持训练 / 推理场景。\n"))
        # Rate units pass S10.
        self.assertEqual(rules("# T\n\n成本 2 元/万词元，速度 50 字/秒，占 4 字节/词元。\n"), [])
        self.assertIn("S11_PROSE_DOT", rules("# T\n\n通俗解释 · 重点总结。\n"))
        # Transliterated names and math dots pass S11.
        self.assertEqual(rules("# T\n\n克劳德·香农提出了信息熵，估算为 6P·D。\n"), [])

    def test_s12_overused_backticks_vs_genuine_code(self):
        # Should fail: numbers, units, models, products, acronyms, CJK metrics.
        for bad in (
            "`248,320`",
            "`54.0 GB`",
            "`64 KiB/tok`",
            "`Qwen3.8-27B`",
            "`Kimi K3`",
            "`PyTorch`",
            "`BF16`",
            "`GQA`",
            "`8×H100`",
            "`$0.018/单`",
            "`案例模型`",
        ):
            self.assertIn("S12_OVER_BACKTICK", rules(f"# T\n\n参考 {bad} 的数值。\n"), bad)

        # Should pass: identifiers, flags, paths, special tokens, -100, shapes, CLI, env vars.
        for good in (
            "`d_model`",
            "`lm_head`",
            "`KVCacheBlock`",
            "`Qwen4Tokenizer`",
            "`Qwen4ExpNGramEmbedding`",
            "`NCCL_P2P_LEVEL`",
            "`--max-num-seqs`",
            "`vllm serve`",
            "`../01-matmul/ex01.py`",
            "`/v1/chat/completions`",
            "`<think>`",
            "`<|im_end|>`",
            '`<doc id="3">…</doc>`',
            "`-100`",
            "`is_causal=True`",
            "`(N, d_in)`",
            "`F.cross_entropy`",
            "`sim_ledger.py`",
        ):
            self.assertEqual(rules(f"# T\n\n调用 {good} 即可。\n"), [], good)

    def test_footer_and_cross_ref_links_are_exempt(self):
        md = (
            "# T\n\n"
            "见 [ZTL-02｜数学｜采样](./02-softmax-sampling.md)。\n\n"
            "---\n\n"
            "[在 Colab 运行](https://colab.research.google.com/github/zyaochen/zero-to-llm/blob/main/colab/01.ipynb) · [目录](./README.md) · [下一篇](./02.md)\n"
        )
        self.assertEqual(rules(md), [])


if __name__ == "__main__":
    unittest.main()
