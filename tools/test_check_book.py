"""Tests for tools/check_book.py: python3 -m unittest discover -s tools"""

import json
import tempfile
import unittest
from pathlib import Path

import check_book

VALID_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" font-family="sans-serif" viewBox="0 0 100 40">'
    '<rect width="100" height="40" fill="#fff"/>'
    "</svg>\n"
)

VALID_NB = json.dumps(
    {"nbformat": 4, "nbformat_minor": 5, "metadata": {}, "cells": [{"cell_type": "code", "source": ["print(1)"]}]}
)

CONFIG = {
    "prefix": "TST",
    "index_stage": "索引",
    "index_assets": "00-index",
    "stages": ["硬件", "系统"],
    "min_cjk": 100,
    "banned_phrases": ["按五步闭环", "KNOWN_ISSUES.md", "回到主线"],
    "require_colab": True,
}


def make_article(**over):
    parts = {
        "head": "# TST-02｜硬件｜性能账本：Roofline 与四笔账",
        "intro": (
            "本篇围绕时间账、性能账本与四笔账展开，把算力、带宽与成本算清楚。"
            "支持引用 [TST-01](./01-arch.md) 与代码目录 [`02-ledger/`](../02-ledger/) "
            "和脚本 [`sim.py`](../02-ledger/sim.py)。"
        ),
        "figs": "![图一标题](assets/02-ledger/fig-01.svg)\n\n![图二标题](assets/02-ledger/fig-02.svg)",
        "math": (
            "行内公式 $`T = T_{\\text{compute}} + W_{\\text{mem}}`$，"
            "单价从 $0.30 到 $2.0，范围 $0.30–$1.50，月费 $1,200，以及 \\$ per token。\n\n"
            "$$\nI = \\frac{\\text{FLOPs}}{\\text{Bytes}}\n$$"
        ),
        "pad": "正文讨论显存带宽与吞吐计算，这是四笔账里的核心算术。" * 8,
        "foot": (
            "---\n\n"
            "[在 Colab 里跑本章练习](https://colab.research.google.com/github/zyaochen/test/blob/main/colab/02-ledger.ipynb)"
            " · 上一章：[TST-01](./01-arch.md) · [目录](./README.md)"
        ),
    }
    parts.update(over)
    order = ("head", "intro", "figs", "math", "pad", "foot")
    return "\n\n".join(parts[k] for k in order) + "\n"


class CheckBookTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        book = root / "book"
        figs = root / "figures"
        colab = root / "colab"

        (book / "assets" / "02-ledger").mkdir(parents=True)
        (book / "assets" / "00-index").mkdir(parents=True)
        (figs / "02-ledger").mkdir(parents=True)
        colab.mkdir(parents=True)
        (root / "02-ledger").mkdir(parents=True)
        (root / "02-ledger" / "sim.py").write_text("print('ok')\n", encoding="utf-8")

        (book / "assets" / "02-ledger" / "fig-01.svg").write_text(VALID_SVG, encoding="utf-8")
        (book / "assets" / "02-ledger" / "fig-02.svg").write_text(VALID_SVG, encoding="utf-8")
        (book / "assets" / "00-index" / "fig-01.svg").write_text(VALID_SVG, encoding="utf-8")
        (figs / "02-ledger" / "01.json").write_text('{"title": "图一标题"}', encoding="utf-8")

        (colab / "01-arch.ipynb").write_text(VALID_NB, encoding="utf-8")
        (colab / "02-ledger.ipynb").write_text(VALID_NB, encoding="utf-8")

        (book / "01-arch.md").write_text(
            "# TST-01｜硬件｜架构\n\n" + "正文。" * 60 + "\n\n"
            "[Colab](https://colab.research.google.com/github/zyaochen/test/blob/main/colab/01-arch.ipynb)"
            " · [目录](./README.md)\n",
            encoding="utf-8",
        )
        (book / "02-ledger.md").write_text(make_article(), encoding="utf-8")
        (book / "README.md").write_text(
            "# TST-00｜索引｜总览\n\n![总览图](assets/00-index/fig-01.svg)\n\n"
            "[TST-01](./01-arch.md) [TST-02](./02-ledger.md)\n",
            encoding="utf-8",
        )

        self.root = root
        self.book = book
        self.figs = figs
        self.colab = colab
        self.saved = (
            check_book.ROOT,
            check_book.BOOK,
            check_book.FIGURES,
            check_book.COLAB,
        )
        check_book.ROOT = root
        check_book.BOOK = book
        check_book.FIGURES = figs
        check_book.COLAB = colab
        check_book.configure(CONFIG)

    def tearDown(self):
        check_book.ROOT, check_book.BOOK, check_book.FIGURES, check_book.COLAB = self.saved
        self.tmp.cleanup()

    def run_check(self, text, strict_links=True):
        p = self.book / "02-ledger.md"
        p.write_text(text, encoding="utf-8")
        return check_book.check_article(p, strict_links=strict_links)

    def test_valid_article_and_ledger_terms_pass(self):
        intro = (
            "本篇围绕时间账、性能账本与四笔账展开，引用开源 tiktoken 与学术论文 ByteRobust，"
            "支持引用 [TST-01](./01-arch.md) 与代码目录 [`02-ledger/`](../02-ledger/) "
            "和脚本 [`sim.py`](../02-ledger/sim.py)。"
        )
        errors, warns = self.run_check(make_article(intro=intro))
        self.assertEqual(errors, [])
        self.assertEqual(warns, [])

    def test_config_rejects_missing_and_unknown_keys(self):
        with self.assertRaises(ValueError):
            check_book.configure({"stages": ["硬件"]})
        with self.assertRaises(ValueError):
            check_book.configure({**CONFIG, "unknown_opt": 1})

    def test_heading_prefix_number_and_stage(self):
        errors, _ = self.run_check(make_article(head="# OTH-02｜硬件｜错前缀"))
        self.assertTrue(any("# TST-NN｜stage｜title" in e for e in errors))

        errors, _ = self.run_check(make_article(head="# TST-03｜硬件｜错编号"))
        self.assertTrue(any("does not match file name" in e for e in errors))

        errors, _ = self.run_check(make_article(head="# TST-02｜未知阶段｜标题"))
        self.assertTrue(any("unknown stage" in e for e in errors))

    def test_index_heading_respects_index_stage(self):
        readme = self.book / "README.md"
        errors, _ = check_book.check_index(readme)
        self.assertEqual(errors, [])

        check_book.configure({**CONFIG, "index_stage": "总览"})
        errors, _ = check_book.check_index(readme)
        self.assertTrue(any("TST-00｜总览｜title" in e for e in errors))
        readme.write_text(
            "# TST-00｜总览｜总览标题\n\n![总览图](assets/00-index/fig-01.svg)\n",
            encoding="utf-8",
        )
        errors, _ = check_book.check_index(readme)
        self.assertEqual(errors, [])

    def test_asset_svg_xml_font_orphan_raster_and_spec_title(self):
        # Spec title mismatch + missing asset + raster extension + empty alt
        figs = (
            "![错标题](assets/02-ledger/fig-01.svg)\n\n"
            "![](assets/02-ledger/fig-02.svg)\n\n"
            "![缺图](assets/02-ledger/fig-99.svg)\n\n"
            "![位图](assets/02-ledger/pic.png)"
        )
        (self.book / "assets" / "02-ledger" / "pic.png").write_bytes(b"PNG")
        (self.book / "assets" / "02-ledger" / "orphan.svg").write_text(VALID_SVG, encoding="utf-8")
        errors, _ = self.run_check(make_article(figs=figs))
        self.assertTrue(any("!= spec title" in e for e in errors))
        self.assertTrue(any("has no alt text" in e for e in errors))
        self.assertTrue(any("fig-99.svg does not exist" in e for e in errors))
        self.assertTrue(any("must be .svg" in e for e in errors))
        self.assertTrue(any("non-svg asset" in e for e in errors))
        self.assertTrue(any("orphan asset assets/02-ledger/orphan.svg" in e for e in errors))

    def test_svg_invalid_xml_and_missing_font_family(self):
        (self.book / "assets" / "02-ledger" / "fig-01.svg").write_text(
            '<svg xmlns="http://www.w3.org/2000/svg"><rect/></svg>', encoding="utf-8"
        )
        (self.book / "assets" / "02-ledger" / "fig-02.svg").write_text(
            '<svg xmlns="http://www.w3.org/2000/svg" font-family="sans-serif"><unclosed></svg>',
            encoding="utf-8",
        )
        errors, _ = self.run_check(make_article())
        self.assertTrue(any("missing font-family=" in e for e in errors))
        self.assertTrue(any("invalid XML" in e for e in errors))

    def test_html_b_tags_and_code_exemption(self):
        pad = (
            "正文讨论显存带宽与吞吐计算。" * 10
            + "\n\n<b>粗体标签</b> 禁止出现，但 `<b>` 和下面代码块里允许：\n\n"
            + "```html\n<b>inside fence</b>\n```\n"
        )
        errors, _ = self.run_check(make_article(pad=pad))
        b_errs = [e for e in errors if "raw HTML tag" in e]
        self.assertEqual(len(b_errs), 2)

    def test_commonmark_cjk_bold_boundary_collisions(self):
        # Legitimate bold patterns must pass
        good = (
            "正文讨论显存带宽与吞吐计算。" * 10
            + "\n\n**主线位置**：**核心结论**在这里。\n\n"
            + "**结论。** 下一句前面有空格所以合法。\n"
        )
        errors, _ = self.run_check(make_article(pad=good))
        self.assertEqual(errors, [])

        # Colliding patterns must fail
        bad = (
            "正文讨论显存带宽与吞吐计算。" * 10
            + "\n\n**结论很重要。**下一句紧贴会炸。\n\n"
            + "这是**「引用」**内容。\n"
        )
        errors, _ = self.run_check(make_article(pad=bad))
        self.assertTrue(any("bold boundary collision" in e for e in errors))
        self.assertGreaterEqual(sum("bold boundary collision" in e for e in errors), 3)

    def test_math_checks_and_currency_allowlist(self):
        bad_math = (
            "行内裸公式 $\\alpha + \\beta$ 和 $O(N^2)$ 与 $0.999^{10}$ 应报错。\n\n"
            "$$\n\n$$\n\n"
            "$$$$\n\n"
            "$$`x + 1`$$\n\n"
            "$$\nx = 1"
        )
        errors, _ = self.run_check(make_article(math=bad_math))
        self.assertEqual(sum("inline math must be written" in e for e in errors), 3)
        self.assertTrue(any("empty display math $$ block" in e for e in errors))
        self.assertTrue(any("empty display math $$" in e for e in errors))
        self.assertTrue(any("without backticks" in e for e in errors))
        self.assertTrue(any("unclosed display math" in e for e in errors))

    def test_links_and_single_file_warning(self):
        intro = "链接 [不存在的章](./99-later.md) 和 [不存在的代码](../99-none/foo.py)。"
        errors, warns = self.run_check(make_article(intro=intro), strict_links=False)
        self.assertTrue(any("99-later.md does not resolve" in w for w in warns))
        self.assertTrue(any("../99-none/foo.py" in e for e in errors))

        errors, _ = self.run_check(make_article(intro=intro), strict_links=True)
        self.assertTrue(any("99-later.md does not resolve" in e for e in errors))

    def test_footer_and_colab_validation(self):
        errors, _ = self.run_check(make_article(foot="---\n\n没有目录也没有链接"))
        self.assertTrue(any("[目录](./README.md)" in e for e in errors))
        self.assertTrue(any("Colab notebook" in e for e in errors))

        wrong_nb = (
            "---\n\n"
            "[Colab](https://colab.research.google.com/github/zyaochen/test/blob/main/colab/01-arch.ipynb)"
            " · [目录](./README.md)"
        )
        errors, _ = self.run_check(make_article(foot=wrong_nb))
        self.assertTrue(any("!= chapter notebook" in e for e in errors))

        (self.colab / "02-ledger.ipynb").write_text("{bad json", encoding="utf-8")
        errors, _ = self.run_check(make_article())
        self.assertTrue(any("invalid JSON" in e for e in errors))

        (self.colab / "02-ledger.ipynb").write_text('{"cells": []}', encoding="utf-8")
        errors, _ = self.run_check(make_article())
        self.assertTrue(any("empty 'cells'" in e for e in errors))

    def test_length_hygiene_boilerplate_and_home_paths(self):
        check_book.configure({**CONFIG, "min_cjk": 300})
        pad = (
            "短正文。"
            + "按五步闭环查看 KNOWN_ISSUES.md 并回到主线。"
            + "这是我们公司的内网链接 https://x.bytedance.net/a 和 feishu.cn。"
            + "正常学术网址 https://people.math.harvard.edu/~ctm/home/text/a.pdf 应放行。\n\n"
            + "```bash\ncd /Users/alice/work && ls /home/bob/data\n```\n"
        )
        errors, _ = self.run_check(make_article(pad=pad))
        self.assertTrue(any("CJK characters, need at least" in e for e in errors))
        self.assertTrue(any("按五步闭环" in e for e in errors))
        self.assertTrue(any("KNOWN_ISSUES.md" in e for e in errors))
        self.assertTrue(any("回到主线" in e for e in errors))
        self.assertTrue(any("我们公司" in e for e in errors))
        self.assertTrue(any("内网" in e for e in errors))
        self.assertTrue(any("bytedance.net" in e for e in errors))
        self.assertTrue(any("feishu.cn" in e for e in errors))
        home_errs = [e for e in errors if "absolute home path" in e]
        self.assertEqual(len(home_errs), 2)

    def test_repo_parity_checks_colab_count_and_global_orphans(self):
        p2 = self.book / "02-ledger.md"
        p2.write_text(make_article(), encoding="utf-8")
        chapters = sorted(self.book.glob("[0-9][0-9]-*.md"))
        readme = self.book / "README.md"
        self.assertEqual(check_book.check_repo_parity(chapters, readme), [])

        (self.colab / "99-extra.ipynb").write_text(VALID_NB, encoding="utf-8")
        (self.book / "assets" / "00-index" / "unused.svg").write_text(VALID_SVG, encoding="utf-8")
        repo_errors = check_book.check_repo_parity(chapters, readme)
        self.assertTrue(any("Colab count 3 != chapter count 2" in e for e in repo_errors))
        self.assertTrue(any("orphan Colab notebook colab/99-extra.ipynb" in e for e in repo_errors))
        self.assertTrue(any("orphan asset assets/00-index/unused.svg" in e for e in repo_errors))


if __name__ == "__main__":
    unittest.main()
