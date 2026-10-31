#!/usr/bin/env python3
"""Stage G 独立结构/哈希/秘密模式 QA；不执行实验。"""

from __future__ import annotations

import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path


REPO = Path("/home/ziang/src/work/msa_lab_seed_v0.2/msa_lab_seed_v0_2")
OUT = REPO / "docs/knowledge/local_extraction/review_handoff"


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main() -> None:
    source = read_csv(OUT / "00_SOURCE_MANIFEST.csv")
    session = read_csv(OUT / "sessions/MANIFEST.csv")
    claims = read_csv(OUT / "00_CLAIM_EVIDENCE_MATRIX.csv")
    errors: list[str] = []
    if len(source) != 1577 or len({r['source_id'] for r in source}) != 1577:
        errors.append("source manifest denominator/uniqueness mismatch")
    source_ids = {r["source_id"] for r in source}
    if not all(r["source_id"] in source_ids for r in claims):
        errors.append("claim references unknown source_id")
    session_ids = {r["source_id"] for r in session}
    if len(session_ids) != 47:
        errors.append(f"published session denominator is {len(session_ids)}, expected 47 after excluding 5 unrelated-cwd false positives")
    bad_hash = bad_json = 0
    fragments: dict[tuple[str, str], list[tuple[int, bytes]]] = {}
    for row in session:
        path = OUT / row["review_path"]
        if not path.is_file() or sha(path) != row["chunk_sha256"]:
            bad_hash += 1
            continue
        if row.get("content_format") == "RAW_JSONL_LINE_FRAGMENT":
            key = (row["source_id"], row["source_line_start"])
            fragments.setdefault(key, []).append((int(row["record_fragment_index"]), path.read_bytes()))
        else:
            with path.open(encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        try:
                            json.loads(line)
                        except json.JSONDecodeError:
                            bad_json += 1
    for parts in fragments.values():
        try:
            json.loads(b"".join(data for _, data in sorted(parts)).decode("utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            bad_json += 1
    if bad_hash:
        errors.append(f"{bad_hash} session chunk hash/file mismatches")
    if bad_json:
        errors.append(f"{bad_json} session JSON lines invalid after redaction")

    dangerous = {
        "github_token": re.compile(rb"(?:github_pat_|gh[pousr]_)[A-Za-z0-9_]{20,}"),
        "openai_key": re.compile(rb"sk-[A-Za-z0-9_-]{20,}"),
        "aws_key": re.compile(rb"AKIA[0-9A-Z]{16}"),
        "google_key": re.compile(rb"AIza[0-9A-Za-z_-]{30,}"),
        "slack_token": re.compile(rb"xox[baprs]-[0-9A-Za-z-]{20,}"),
        "jwt": re.compile(rb"eyJ[A-Za-z0-9_-]{10,}\\.eyJ[A-Za-z0-9_-]{10,}\\.[A-Za-z0-9_-]{10,}"),
        "private_key": re.compile(rb"-----BEGIN (?:OPENSSH|RSA|EC|DSA) PRIVATE KEY-----"),
        "auth_header": re.compile(rb"(?i)authorization\\?\"?\s*[:=]\s*\\?\"?(?:bearer|basic)\s+(?!REDACTED_SECRET)[A-Za-z0-9._~+/=-]{12,}"),
    }
    secret_hits: Counter[str] = Counter()
    secret_files: set[str] = set()
    files = [p for p in OUT.rglob("*") if p.is_file() and "_planning" not in p.parts]
    utf8_fail = []
    for path in files:
        data = path.read_bytes()
        try:
            data.decode("utf-8")
        except UnicodeDecodeError:
            utf8_fail.append(str(path.relative_to(OUT)))
        for name, pattern in dangerous.items():
            count = len(pattern.findall(data))
            if count:
                secret_hits[name] += count
                secret_files.add(str(path.relative_to(OUT)))
    if secret_hits:
        errors.append("unredacted credential-like patterns remain")
    if utf8_fail:
        errors.append(f"non-UTF8 files: {len(utf8_fail)}")

    required = [
        "README.md", "00_SOURCE_MANIFEST.csv", "00_CLAIM_EVIDENCE_MATRIX.csv",
        "sessions/MANIFEST.csv",
        *[f"workstreams/{n}" for n in [
            "W01_P1_LEARNING.md", "W02_INDEX_SELECTION_LEARNING.md", "W03_KL_RESUME_LEARNING.md",
            "W04_ROUTER_FITTING.md", "W05_FUNCTION_ORACLE.md", "W06_C07_GATE.md",
            "W07_PHASE3_COVERAGE.md", "W08_SESSION_HISTORY.md", "W09_PROVENANCE.md"]],
    ]
    missing = [name for name in required if not (OUT / name).is_file()]
    if missing:
        errors.append("missing required files: " + ", ".join(missing))

    status = Counter(r["publication_status"] for r in source)
    largest = sorted(((p.stat().st_size, str(p.relative_to(OUT))) for p in files), reverse=True)[:10]
    redacted_chunks = sum(int(r["redacted_secret_matches"]) > 0 for r in session)
    redaction_matches = sum(int(r["redacted_secret_matches"]) for r in session)
    report = f"""# Stage G 独立 QA

状态：**{'PASS' if not errors else 'FAIL'}**。

## 结构与来源

- source manifest：`{len(source)}` 行，唯一 source ID `{len(source_ids)}`。
- publication status：`{dict(status)}`。
- sessions：Stage F marker match `52`，Stage G 排除其他项目 cwd 假阳性 `5`，实际发布 `{len(session_ids)}` 个 source、`{len(session)}` 个 chunks；chunk hash mismatch `{bad_hash}`，无效 JSONL 行 `{bad_json}`。
- claim matrix：`{len(claims)}` 条；未知 source ID 引用 `0`。
- runs 可读文件数：`{sum(1 for p in (OUT / 'runs').rglob('*') if p.is_file())}`。

## 安全与可读性

- 扫描交付文件数：`{len(files)}`；UTF-8 失败：`{len(utf8_fail)}`。
- 已在组装阶段替换 credential-like 字段：`{redaction_matches}` 个匹配，分布于 `{redacted_chunks}` 个 session chunks；manifest 逐 chunk 登记。
- QA 后残留高风险凭据模式：`{dict(secret_hits) if secret_hits else '无'}`。
- 未上传 9 个 non-project sessions；checkpoint/权重/trace 与无必要大表保持 INDEX_ONLY。

## 最大文件（bytes）

""" + "\n".join(f"- `{size}` `{name}`" for size, name in largest) + "\n\n"
    if errors:
        report += "## 失败项\n\n" + "\n".join(f"- {error}" for error in errors) + "\n"
    else:
        report += "## 结论边界\n\n此 PASS 只证明交付结构、来源分母、文本/哈希一致性与所列高风险秘密模式检查通过；不证明历史实验已重现、学习结论已验收或缺失证据不存在。\n"
    (OUT / "00_INDEPENDENT_QA.md").write_text(report, encoding="utf-8")
    print(json.dumps({"status": "PASS" if not errors else "FAIL", "errors": errors, "sources": len(source), "sessions": len(session_ids), "chunks": len(session), "files": len(files), "secret_hits": dict(secret_hits)}, ensure_ascii=False))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
