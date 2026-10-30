#!/usr/bin/env python3
"""检查 MSA Markdown Wiki 的内链、来源路径和基本证据字段；标准库实现。"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]
WIKI = ROOT / "docs" / "knowledge" / "pilot"
CONTENT_PAGES = {"gqa-sharing.md", "support.md", "execution-cost.md", "scan-cost.md", "routing-evidence.md"}
LINK_RE = re.compile(r"\]\(([^)]+)\)")
SOURCE_RE = re.compile(
    r"https://github\.com/yza-thu-eiri/msa-lab/blob/[0-9a-f]{40}/([^)\s#]+)"
)


def lint() -> tuple[int, int, list[str]]:
    if not WIKI.is_dir():
        return 0, 0, [f"Wiki 目录不存在: {WIKI}"]
    checked = 0
    errors: list[str] = []
    for page in sorted(WIKI.glob("*.md")):
        data = page.read_text(encoding="utf-8")
        if page.name in CONTENT_PAGES:
            for required in ("核心命题", "来源"):
                if required not in data:
                    errors.append(f"{page.relative_to(ROOT)}: 缺少 {required}")
        for m in LINK_RE.finditer(data):
            target = unquote(m.group(1).split("#", 1)[0].strip())
            if not target or "://" in target or target.startswith("mailto:"):
                continue
            checked += 1
            dest = (page.parent / target).resolve()
            if not dest.is_relative_to(ROOT.resolve()) or not dest.is_file():
                errors.append(f"{page.relative_to(ROOT)}: 断链 {target}")
        for m in SOURCE_RE.finditer(data):
            checked += 1
            source = ROOT / unquote(m.group(1))
            if not source.is_file():
                errors.append(f"{page.relative_to(ROOT)}: 缺失源码来源 {m.group(1)}")
    missing_pages = CONTENT_PAGES - {p.name for p in WIKI.glob("*.md")}
    errors.extend(f"缺少必要概念页 {name}" for name in sorted(missing_pages))
    return len(list(WIKI.glob("*.md"))), checked, errors


def main() -> int:
    pages, links, errors = lint()
    print(f"Wiki pages={pages}, checked_links_and_sources={links}, errors={len(errors)}")
    for error in errors:
        print(f"ERROR: {error}", file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
