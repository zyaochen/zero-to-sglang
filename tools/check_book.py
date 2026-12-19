#!/usr/bin/env python3
"""Check book/ chapters, assets, SVGs, math, links, and Colab parity.

  python3 tools/check_book.py --all                     # every chapter, index, assets, and Colabs
  python3 tools/check_book.py book/01-some-chapter.md   # one or more specific files

Book-specific settings (prefix, stages, index_stage, min_cjk, banned_phrases) live in
book.json at the repository root. ERROR lines fail the run (exit 1); WARN lines are
printed for review.
"""

import json
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BOOK = ROOT / "book"
FIGURES = ROOT / "figures"
COLAB = ROOT / "colab"
CONFIG = ROOT / "book.json"

DEFAULTS = {
    "index_stage": "索引",
    "index_assets": "",
    "min_cjk": 6500,
    "banned_phrases": [],
    "require_colab": True,
}
META_KEYS = {"title", "repo", "github_user", "author", "description"}

# Configured by configure() from book.json.
PREFIX = ""
INDEX_STAGE = DEFAULTS["index_stage"]
INDEX_ASSETS = DEFAULTS["index_assets"]
STAGES = set()
LIMITS = dict(DEFAULTS)
BANNED_PHRASES = []
HEADING = re.compile(r"^$")

FENCE = re.compile(r"^\s*(`{3,}|~{3,})")
INLINE_MATH = re.compile(r"\$`[^`\n]+`\$")
CODE_SPAN = re.compile(r"(`+)(?:.+?)\1")
FIG = re.compile(r"!\[([^\]]*)\]\((assets/[^)\s]+)\)")
FIG_SPEC_PATH = re.compile(r"^assets/([^/]+)/fig-(\d+)\.svg$")
MD_LINK = re.compile(r"(?<!!)\[(?:[^\[\]]|\[[^\]]*\])*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
SVG_OPEN_TAG = re.compile(r"<svg\b[^>]*>", re.DOTALL)
RAW_B_TAG = re.compile(r"</?b\b[^>]*>", re.IGNORECASE)
DOUBLE_STAR = re.compile(r"(?<!\*)\*\*(?!\*)")
PUNCT_CLOSE = set("。，、；：！？）】》」』”’.,;:!?)]\"'")
PUNCT_OPEN = set("（【《「『“‘([\"'")
WORD_OR_CJK = re.compile(r"[一-鿿A-Za-z0-9]")
CJK_RE = re.compile(r"[一-鿿]")

CURRENCY = re.compile(
    r"\$\d[\d,]*(?:\.\d+)?(?:\s*[KMBTkmbt](?![A-Za-z0-9_]))?"
    r"(?![\d.,\\^_{}=+*]|(?:\s*[-+*/=]\s*\d)|\$)"
)
BARE_INLINE_MATH = re.compile(r"\$(?!\s)([^$\n]+?)(?<!\s)\$")

COLAB_LINK = re.compile(
    r"https://colab\.research\.google\.com/github/[^)\s]+/colab/([^)\s/]+\.ipynb)"
)
FOOTER_INDEX = re.compile(r"\[目录\]\((\./)?README\.md\)")
HOME_PATH = re.compile(
    r"(?<![A-Za-z0-9._~:/-])(?:/Users/[^/\s\"'`<>]+|/home/[A-Za-z0-9._-]+)"
)

BANNED_INTERNAL = [
    "公司内部",
    "我们公司",
    "我司",
    "内网",
    "bytedance.net",
    "byted.org",
    "larkoffice.com",
    "feishu.cn",
]


def configure(cfg):
    """Apply a book.json dict: prefix and stages are required, optional keys default."""
    global PREFIX, INDEX_STAGE, INDEX_ASSETS, STAGES, LIMITS, BANNED_PHRASES, HEADING
    missing = [k for k in ("prefix", "stages") if not cfg.get(k)]
    if missing:
        raise ValueError(f"book.json is missing {missing}")
    unknown = set(cfg) - set(DEFAULTS) - META_KEYS - {"prefix", "stages"}
    if unknown:
        raise ValueError(f"book.json has unknown keys {sorted(unknown)}")
    PREFIX = cfg["prefix"]
    STAGES = set(cfg["stages"])
    LIMITS = {**DEFAULTS, **{k: cfg[k] for k in DEFAULTS if k in cfg}}
    INDEX_STAGE = LIMITS["index_stage"]
    INDEX_ASSETS = LIMITS["index_assets"]
    BANNED_PHRASES = list(LIMITS["banned_phrases"])
    HEADING = re.compile(rf"^# {re.escape(PREFIX)}-(\d{{2}})｜([^｜]+)｜(.+)$")


def strip_code(text):
    """Blank out fenced code blocks while preserving line numbers."""
    out, fenced = [], None
    for line in text.splitlines():
        m = FENCE.match(line)
        if fenced:
            if m and m.group(1)[0] == fenced[0] and len(m.group(1)) >= len(fenced):
                fenced = None
            out.append("")
            continue
        if m:
            fenced = m.group(1)
            out.append("")
            continue
        out.append(line)
    return "\n".join(out)


def check_svg_file(svg_path):
    """Verify an SVG parses as valid XML and sets font-family on its <svg> open tag."""
    errors = []
    rel = svg_path.relative_to(BOOK).as_posix()
    try:
        raw = svg_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        return [f"SVG {rel} cannot be read as UTF-8: {exc}"]
    try:
        ET.fromstring(raw)
    except ET.ParseError as exc:
        errors.append(f"SVG {rel} is invalid XML: {exc}")
    open_tag = SVG_OPEN_TAG.search(raw)
    if not open_tag or "font-family=" not in open_tag.group(0):
        errors.append(f"SVG {rel} missing font-family= in <svg> open tag")
    return errors


def check_notebook(nb_path):
    """Verify a Colab .ipynb file exists, parses as valid JSON, and has non-empty cells."""
    if not nb_path.is_file():
        return [f"Colab notebook colab/{nb_path.name} does not exist"]
    try:
        data = json.loads(nb_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return [f"Colab notebook colab/{nb_path.name} is invalid JSON: {exc}"]
    if not isinstance(data, dict) or not isinstance(data.get("cells"), list):
        return [f"Colab notebook colab/{nb_path.name} missing 'cells' list"]
    if not data["cells"]:
        return [f"Colab notebook colab/{nb_path.name} has empty 'cells'"]
    return []


def figure_checks(prose, asset_folder=None):
    """Check Markdown figure refs, SVG quality, spec title parity, and local orphans."""
    errors, used = [], []
    checked_svgs = set()
    for alt, src in FIG.findall(prose):
        used.append(src)
        if not alt.strip():
            errors.append(f"figure {src} has no alt text")
        if not src.lower().endswith(".svg"):
            errors.append(f"figure {src} must be .svg (raster images are forbidden)")
        target = BOOK / src
        if not target.is_file():
            errors.append(f"figure {src} does not exist")
            continue
        if src.lower().endswith(".svg") and src not in checked_svgs:
            checked_svgs.add(src)
            errors += check_svg_file(target)
        fm = FIG_SPEC_PATH.match(src)
        if fm and FIGURES.is_dir():
            spec = FIGURES / fm.group(1) / f"{fm.group(2)}.json"
            if spec.is_file():
                data = json.loads(spec.read_text(encoding="utf-8"))
                if data.get("title") and data["title"] != alt:
                    errors.append(
                        f"figure {src} alt {alt!r} != spec title {data['title']!r}"
                    )

    if asset_folder:
        folder = BOOK / "assets" / asset_folder
        if folder.is_dir():
            used_set = set(used)
            for f in sorted(folder.rglob("*")):
                if not f.is_file():
                    continue
                rel = f.relative_to(BOOK).as_posix()
                if f.suffix.lower() != ".svg":
                    errors.append(f"non-svg asset {rel} is forbidden")
                elif rel not in checked_svgs:
                    checked_svgs.add(rel)
                    errors += check_svg_file(f)
                if rel not in used_set:
                    errors.append(f"orphan asset {rel} is not referenced")
    return errors, used


def html_and_bold_checks(prose):
    """Reject raw <b>/</b> tags and CommonMark CJK bold-boundary collisions."""
    errors = []
    for lineno, line in enumerate(prose.splitlines(), 1):
        clean = INLINE_MATH.sub("X", line)
        clean = CODE_SPAN.sub("X", clean)
        for m in RAW_B_TAG.finditer(clean):
            errors.append(f"line {lineno}: raw HTML tag {m.group(0)!r} is forbidden")
        positions = [m.start() for m in DOUBLE_STAR.finditer(clean)]
        for idx in range(0, len(positions) - 1, 2):
            o, c = positions[idx], positions[idx + 1]
            before_c = clean[c - 1] if c > 0 else " "
            after_c = clean[c + 2] if c + 2 < len(clean) else " "
            if before_c in PUNCT_CLOSE and WORD_OR_CJK.match(after_c):
                snippet = clean[o : min(len(clean), c + 6)]
                errors.append(
                    f"line {lineno}: CommonMark bold boundary collision near {snippet!r}"
                )
            before_o = clean[o - 1] if o > 0 else " "
            after_o = clean[o + 2] if o + 2 < len(clean) else " "
            if WORD_OR_CJK.match(before_o) and after_o in PUNCT_OPEN:
                snippet = clean[max(0, o - 4) : min(len(clean), c + 4)]
                errors.append(
                    f"line {lineno}: CommonMark bold boundary collision near {snippet!r}"
                )
    return errors


def math_checks(prose):
    """Enforce $$...$$ display math and $`...`$ inline math while allowing currency."""
    errors = []
    in_display = False
    display_start = 0
    display_has_body = False

    for lineno, line in enumerate(prose.splitlines(), 1):
        stripped = line.strip()
        if stripped == "$$":
            if not in_display:
                in_display = True
                display_start = lineno
                display_has_body = False
            else:
                if not display_has_body:
                    errors.append(f"line {display_start}: empty display math $$ block")
                in_display = False
            continue
        if in_display:
            if stripped:
                display_has_body = True
            continue
        if stripped.startswith("$$"):
            if re.fullmatch(r"\$\$\s*\$\$", stripped):
                errors.append(f"line {lineno}: empty display math $$")
            elif "$$`" in line:
                errors.append(
                    f"line {lineno}: display math must be $$...$$ without backticks"
                )
            elif not stripped.endswith("$$") or len(stripped) < 4:
                in_display = True
                display_start = lineno
                display_has_body = bool(stripped[2:].strip())
            continue

        rest = re.sub(r"\\\$", " ", line)
        rest = INLINE_MATH.sub(" ", rest)
        rest = CODE_SPAN.sub(" ", rest)
        if "$$" in rest:
            errors.append(f"line {lineno}: accidental $$ in prose")
            continue
        rest = CURRENCY.sub(" ", rest)
        for m in BARE_INLINE_MATH.finditer(rest):
            errors.append(
                f"line {lineno}: inline math must be written $`...`$ (found {m.group(0)!r})"
            )

    if in_display:
        errors.append(f"line {display_start}: unclosed display math $$ block")
    return errors


def link_checks(prose, strict_links=True):
    """Verify relative .md links inside book/ and ../<path> links into repo root."""
    errors, warns = [], []
    root_resolved = ROOT.resolve()
    for line in prose.splitlines():
        clean = INLINE_MATH.sub(" ", line)
        clean = CODE_SPAN.sub(" ", clean)
        for raw in MD_LINK.findall(clean):
            target = raw[1:-1] if raw.startswith("<") and raw.endswith(">") else raw
            target = target.split("#", 1)[0]
            if not target or target.startswith(("http://", "https://", "mailto:", "tel:")):
                continue
            if target.startswith("../"):
                resolved = (BOOK / target).resolve()
                try:
                    resolved.relative_to(root_resolved)
                except ValueError:
                    errors.append(f"link {target!r} escapes repository root")
                    continue
                if not resolved.exists():
                    errors.append(f"link {target!r} does not resolve")
            elif target.endswith(".md"):
                resolved = (BOOK / target).resolve()
                if not resolved.is_file():
                    msg = f"link to {target} does not resolve"
                    (errors if strict_links else warns).append(msg)
    return errors, warns


def hygiene_checks(text, prose):
    """Check banned internal/employer terms, configured boilerplate phrases, and home paths."""
    errors = []
    low = prose.lower()
    for term in BANNED_INTERNAL:
        for hit in re.finditer(re.escape(term.lower()), low):
            ctx = prose[max(0, hit.start() - 15) : hit.end() + 15]
            errors.append(f"banned term {hit.group(0)!r} near: {ctx!r}")
    for phrase in BANNED_PHRASES:
        for hit in re.finditer(re.escape(phrase), prose):
            ctx = prose[max(0, hit.start() - 15) : hit.end() + 15]
            errors.append(f"banned boilerplate {hit.group(0)!r} near: {ctx!r}")
    for hit in HOME_PATH.finditer(text):
        errors.append(f"absolute home path {hit.group(0)!r}")
    return errors


def check_article(path, strict_links=True):
    """Run all chapter checks on a numbered book/NN-*.md file."""
    errors, warns = [], []
    text = path.read_text(encoding="utf-8")
    prose = strip_code(text)
    lines = text.splitlines()

    m = HEADING.match(lines[0]) if lines else None
    if not m:
        errors.append(f'first line must be "# {PREFIX}-NN｜stage｜title"')
    else:
        if m.group(1) != path.name[:2]:
            errors.append(
                f"heading number {PREFIX}-{m.group(1)} does not match file name"
            )
        if m.group(2) not in STAGES:
            errors.append(f"unknown stage {m.group(2)!r}; one of {sorted(STAGES)}")

    fig_errors, _ = figure_checks(prose, asset_folder=path.stem)
    errors += fig_errors
    errors += html_and_bold_checks(prose)
    errors += math_checks(prose)

    link_err, link_warn = link_checks(prose, strict_links=strict_links)
    errors += link_err
    warns += link_warn

    tail = "\n".join(lines[-5:])
    if not FOOTER_INDEX.search(tail):
        errors.append("footer must link [目录](./README.md)")
    if LIMITS["require_colab"]:
        cm = COLAB_LINK.search(tail)
        expected_nb = f"{path.stem}.ipynb"
        if not cm:
            errors.append(f"footer must link Colab notebook colab/{expected_nb}")
        elif cm.group(1) != expected_nb:
            errors.append(
                f"footer Colab link {cm.group(1)!r} != chapter notebook {expected_nb!r}"
            )
        else:
            errors += check_notebook(COLAB / expected_nb)

    cjk = len(CJK_RE.findall(text))
    if cjk < LIMITS["min_cjk"]:
        errors.append(f"{cjk} CJK characters, need at least {LIMITS['min_cjk']}")

    errors += hygiene_checks(text, prose)
    return errors, warns


def check_index(path, strict_links=True):
    """Run overview checks on book/README.md."""
    errors, warns = [], []
    text = path.read_text(encoding="utf-8")
    prose = strip_code(text)
    lines = text.splitlines()

    m = HEADING.match(lines[0]) if lines else None
    if not m or m.group(1) != "00" or m.group(2) != INDEX_STAGE:
        errors.append(f'first line must be "# {PREFIX}-00｜{INDEX_STAGE}｜title"')

    fig_errors, _ = figure_checks(prose, asset_folder=INDEX_ASSETS or None)
    errors += fig_errors
    errors += html_and_bold_checks(prose)
    errors += math_checks(prose)

    link_err, link_warn = link_checks(prose, strict_links=strict_links)
    errors += link_err
    warns += link_warn

    errors += hygiene_checks(text, prose)
    return errors, warns


def check_repo_parity(chapters, index_path):
    """Check repo-wide asset quality/orphans and Colab notebook parity (--all mode)."""
    errors = []
    used_assets = set()
    for p in list(chapters) + ([index_path] if index_path.is_file() else []):
        prose = strip_code(p.read_text(encoding="utf-8"))
        for _, src in FIG.findall(prose):
            used_assets.add(src)

    assets_root = BOOK / "assets"
    if assets_root.is_dir():
        for f in sorted(assets_root.rglob("*")):
            if not f.is_file():
                continue
            rel = f.relative_to(BOOK).as_posix()
            if f.suffix.lower() != ".svg":
                errors.append(f"non-svg asset {rel} is forbidden")
            else:
                errors += check_svg_file(f)
            if rel not in used_assets:
                errors.append(f"orphan asset {rel} is not referenced")

    if LIMITS["require_colab"]:
        notebooks = sorted(COLAB.glob("*.ipynb")) if COLAB.is_dir() else []
        if len(notebooks) != len(chapters):
            errors.append(
                f"Colab count {len(notebooks)} != chapter count {len(chapters)}"
            )
        ch_stems = {p.stem for p in chapters}
        nb_stems = {nb.stem for nb in notebooks}
        for missing in sorted(ch_stems - nb_stems):
            errors.append(f"missing Colab notebook colab/{missing}.ipynb")
        for extra in sorted(nb_stems - ch_stems):
            errors.append(f"orphan Colab notebook colab/{extra}.ipynb")
        for nb in notebooks:
            errors += check_notebook(nb)
    return errors


def main(argv):
    if not CONFIG.is_file():
        print(f"missing {CONFIG}: it sets the chapter prefix, stages, and thresholds")
        return 2
    configure(json.loads(CONFIG.read_text(encoding="utf-8")))
    all_mode = "--all" in argv
    chapters = sorted(BOOK.glob("[0-9][0-9]-*.md"))
    index_path = BOOK / "README.md"
    paths = (
        chapters + [index_path]
        if all_mode
        else [Path(a).resolve() for a in argv if not a.startswith("--")]
    )
    if not paths:
        print(__doc__)
        return 2
    bad = 0
    for p in paths:
        fn = check_index if p.name == "README.md" else check_article
        errors, warns = fn(p, strict_links=all_mode)
        status = "FAIL" if errors else "OK  "
        try:
            rel = p.relative_to(ROOT)
        except ValueError:
            rel = p
        print(f"{status} {rel}")
        for e in errors:
            print(f"  ERROR {e}")
        for w in warns:
            print(f"  WARN  {w}")
        bad += bool(errors)

    repo_errors = check_repo_parity(chapters, index_path) if all_mode else []
    if repo_errors:
        print("FAIL repo-parity")
        for e in repo_errors:
            print(f"  ERROR {e}")
        bad += 1

    total = len(paths) + (1 if all_mode and repo_errors else 0)
    print(f"{total - bad}/{total} checks pass")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
