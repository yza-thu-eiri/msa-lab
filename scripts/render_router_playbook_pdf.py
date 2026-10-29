#!/usr/bin/env python3
"""把 Router 调查文档渲染为适合外部分享的自包含 PDF。"""

from __future__ import annotations

import argparse
import base64
import html
from pathlib import Path
import re
import subprocess
import tempfile

import markdown


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = ROOT / "docs/learning/ROUTER_TRAINING_DIAGNOSTIC_PLAYBOOK.md"
DEFAULT_OUTPUT = ROOT / "docs/learning/exports/MSA_Router_Investigation_Playbook_zh.pdf"
DEFAULT_TITLE = "MSA Router 探案笔记（查账版）"
DEFAULT_SUBTITLE = "从 Routing-KL 训练异常，到 support 策略、真实稀疏切换与多层传播"
DEFAULT_META = "完整证据总账 · P2-C06 / P2-C07 · 2026-10-29"
CHROMIUM_CANDIDATES = (
    Path.home() / ".cache/ms-playwright/chromium-1228/chrome-linux64/chrome",
    Path("/usr/bin/google-chrome"),
    Path("/usr/bin/chromium"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--title", default=DEFAULT_TITLE)
    parser.add_argument("--subtitle", default=DEFAULT_SUBTITLE)
    parser.add_argument("--meta", default=DEFAULT_META)
    parser.add_argument("--eyebrow", default="AI SYSTEMS RESEARCH · INVESTIGATION REPORT")
    return parser.parse_args()


def replace_equations(source: str) -> str:
    equations = {
        """\\[
D_{KL}(P_{main}\\|P_{index}) = \\sum_j P_{main,j}
\\log \\frac{P_{main,j}}{P_{index,j}},
\\]""": """<div class="equation" aria-label="KL divergence">
<math display="block"><mrow><msub><mi>D</mi><mi>KL</mi></msub><mo>(</mo><msub><mi>P</mi><mi>main</mi></msub><mo>∥</mo><msub><mi>P</mi><mi>index</mi></msub><mo>)</mo><mo>=</mo><munder><mo>∑</mo><mi>j</mi></munder><msub><mi>P</mi><mrow><mi>main</mi><mo>,</mo><mi>j</mi></mrow></msub><mo>log</mo><mfrac><msub><mi>P</mi><mrow><mi>main</mi><mo>,</mo><mi>j</mi></mrow></msub><msub><mi>P</mi><mrow><mi>index</mi><mo>,</mo><mi>j</mi></mrow></msub></mfrac></mrow></math>
</div>""",
        """\\[
N_{eff}=\\frac{\\sum_{j\\in block}p_j}{\\max_{j\\in block}p_j}.
\\]""": """<div class="equation" aria-label="effective support size">
<math display="block"><mrow><msub><mi>N</mi><mi>eff</mi></msub><mo>=</mo><mfrac><munder><mo>∑</mo><mrow><mi>j</mi><mo>∈</mo><mi>block</mi></mrow></munder><msub><mi>p</mi><mi>j</mi></msub><munder><mo>max</mo><mrow><mi>j</mi><mo>∈</mo><mi>block</mi></mrow></munder><msub><mi>p</mi><mi>j</mi></msub></mfrac><mo>.</mo></mrow></math>
</div>""",
    }
    for latex, mathml in equations.items():
        if latex in source:
            source = source.replace(latex, mathml)
    return source


def image_data_url(path: Path) -> str:
    mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def make_external_html(source_path: Path) -> tuple[str, str]:
    source = replace_equations(source_path.read_text(encoding="utf-8"))
    md = markdown.Markdown(
        extensions=["tables", "fenced_code", "toc", "sane_lists"],
        extension_configs={"toc": {"permalink": False, "toc_depth": "2-4"}},
    )
    body = md.convert(source)

    def embed_image(match: re.Match[str]) -> str:
        prefix, relative, suffix = match.groups()
        path = (source_path.parent / html.unescape(relative)).resolve()
        if not path.exists():
            raise FileNotFoundError(path)
        return f'{prefix}{image_data_url(path)}{suffix}'

    body = re.sub(r'(<img\s+[^>]*src=")([^"]+)("[^>]*>)', embed_image, body)

    # 外部分享版不暴露本机/仓库路径；目录锚点和互联网引用仍保持可点击。
    body = re.sub(
        r'<a href="(?!https?://|#)([^"]+)">(.*?)</a>',
        r'<span class="artifact-ref">\2</span>',
        body,
        flags=re.DOTALL,
    )
    body = re.sub(r'<a href="(https?://[^"]+)"', r'<a class="external" href="\1"', body)
    return md.toc, body


CSS = r"""
@page {
  size: A4;
  margin: 18mm 16mm 18mm 16mm;
  @bottom-center {
    content: "MSA Router 调查  ·  " counter(page) " / " counter(pages);
    color: #7b8493;
    font-size: 8.5pt;
  }
}
@page:first { @bottom-center { content: none; } }
* { box-sizing: border-box; }
html { font-size: 10.5pt; }
body {
  margin: 0;
  color: #1c2430;
  font-family: "Noto Sans SC", "Microsoft YaHei", sans-serif;
  line-height: 1.72;
  -webkit-print-color-adjust: exact;
  print-color-adjust: exact;
}
.cover {
  height: 255mm;
  display: flex;
  flex-direction: column;
  justify-content: center;
  page-break-after: always;
  position: relative;
  padding: 12mm 8mm 25mm;
}
.cover::before {
  content: "";
  position: absolute;
  top: 15mm; left: 8mm; width: 34mm; height: 4px;
  background: #2f6f73;
}
.cover .eyebrow { color: #2f6f73; letter-spacing: .12em; font-weight: 700; font-size: 10pt; }
.cover h1 { font-size: 31pt; line-height: 1.22; margin: 10mm 0 7mm; color: #152b3a; }
.cover .subtitle { font-size: 15pt; color: #51606f; max-width: 145mm; }
.cover .meta { margin-top: 25mm; color: #7b8493; font-size: 10pt; }
.toc-page { page-break-after: always; }
.toc-page h1 { font-size: 24pt; margin-bottom: 8mm; }
.toc ul { list-style: none; padding-left: 0; }
.toc ul ul { padding-left: 5mm; }
.toc li { margin: 1.4mm 0; }
.toc a { color: #334b5c; text-decoration: none; }
.toc > ul > li > a { font-weight: 700; color: #18384a; }
main > h1:first-child { display: none; }
h1, h2, h3, h4 { color: #15384a; line-height: 1.35; page-break-after: avoid; }
h2 { font-size: 21pt; margin: 14mm 0 5mm; padding-bottom: 2.5mm; border-bottom: 1.5px solid #a9c8c8; }
h2[id^="主案"] { page-break-before: always; color: #154e52; border-bottom-color: #4c8e91; }
h3 { font-size: 15.5pt; margin: 9mm 0 3mm; }
h4 { font-size: 12.2pt; margin: 6mm 0 2mm; color: #315767; }
p { margin: 0 0 3.5mm; orphans: 3; widows: 3; }
blockquote {
  margin: 0 0 8mm;
  padding: 4mm 5mm;
  border-left: 4px solid #5b9294;
  background: #edf6f5;
  color: #354b57;
}
table { width: 100%; border-collapse: collapse; margin: 4mm 0 7mm; font-size: 8.5pt; page-break-inside: auto; }
thead { display: table-header-group; }
tr { page-break-inside: avoid; }
th { background: #dfeeed; color: #163e47; font-weight: 700; }
th, td { border: 1px solid #b8c7cb; padding: 2.2mm 2.4mm; text-align: left; vertical-align: top; }
h2[id^="主案"] + table { font-size: 8.8pt; box-shadow: 0 0 0 1px #7fa9aa inset; }
h2[id^="主案"] + table td:first-child { width: 27mm; white-space: nowrap; font-weight: 700; color: #315c61; background: #f0f7f6; }
code { font-family: "DejaVu Sans Mono", monospace; font-size: .88em; color: #7a2e45; background: #f5f1f2; padding: .1em .25em; border-radius: 3px; }
pre { white-space: pre-wrap; word-break: break-word; margin: 4mm 0 6mm; padding: 4mm; border: 1px solid #ccd6da; border-radius: 5px; background: #f6f8f9; page-break-inside: avoid; }
pre code { color: #243744; background: transparent; padding: 0; }
img { display: block; max-width: 95%; max-height: 175mm; margin: 5mm auto 7mm; page-break-inside: avoid; }
.equation { margin: 5mm auto 7mm; text-align: center; font-family: "Noto Serif SC", serif; font-size: 13pt; page-break-inside: avoid; }
math { font-family: "STIX Two Math", "Cambria Math", serif; }
a { color: #176a75; text-decoration: none; }
.artifact-ref { color: #425c68; font-weight: 500; }
hr { border: 0; border-top: 1px solid #c9d2d5; margin: 8mm 0; }
strong { color: #173f4e; }
"""


def render_html(
    source: Path,
    *,
    title: str = DEFAULT_TITLE,
    subtitle: str = DEFAULT_SUBTITLE,
    meta: str = DEFAULT_META,
    eyebrow: str = "AI SYSTEMS RESEARCH · INVESTIGATION REPORT",
) -> str:
    toc, body = make_external_html(source)
    safe_title = html.escape(title)
    safe_subtitle = html.escape(subtitle)
    safe_meta = html.escape(meta)
    safe_eyebrow = html.escape(eyebrow)
    return f"""<!doctype html>
<html lang="zh-CN">
<head><meta charset="utf-8"><title>{safe_title}</title><style>{CSS}</style></head>
<body>
  <section class="cover">
    <div class="eyebrow">{safe_eyebrow}</div>
    <h1>{safe_title}</h1>
    <div class="subtitle">{safe_subtitle}</div>
    <div class="meta">{safe_meta}</div>
  </section>
  <section class="toc-page"><h1>目录</h1><nav class="toc">{toc}</nav></section>
  <main>{body}</main>
</body></html>"""


def find_chromium() -> Path:
    for candidate in CHROMIUM_CANDIDATES:
        if candidate.exists():
            return candidate
    raise FileNotFoundError("找不到可用 Chromium")


def main() -> None:
    args = parse_args()
    source = args.source.resolve()
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    html_text = render_html(
        source,
        title=args.title,
        subtitle=args.subtitle,
        meta=args.meta,
        eyebrow=args.eyebrow,
    )
    with tempfile.TemporaryDirectory(prefix="router-playbook-pdf-") as directory:
        html_path = Path(directory) / "playbook.html"
        html_path.write_text(html_text, encoding="utf-8")
        command = [
            str(find_chromium()),
            "--headless=new",
            "--no-sandbox",
            "--disable-gpu",
            "--disable-dev-shm-usage",
            "--allow-file-access-from-files",
            "--no-pdf-header-footer",
            f"--print-to-pdf={output}",
            html_path.as_uri(),
        ]
        subprocess.run(command, check=True, capture_output=True, text=True)
    if not output.exists() or output.stat().st_size == 0:
        raise RuntimeError("Chromium 未生成 PDF")
    print(output)


if __name__ == "__main__":
    main()
