#!/usr/bin/env python3
"""Stage G 本地、Git index 与远端 commit-tree QA；不执行实验。"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import subprocess
from collections import Counter
from pathlib import Path, PurePosixPath


SCRIPT = Path(__file__).resolve()
REPO = SCRIPT.parents[5]
OUT = SCRIPT.parents[1]
OUT_REPO = OUT.relative_to(REPO).as_posix()
RUNS_REPO = f"{OUT_REPO}/runs"
EXPECTED_RUN_FILES = 168


def git(*args: str, binary: bool = False) -> str | bytes:
    result = subprocess.run(
        ["git", *args], cwd=REPO, check=True, capture_output=True,
        text=not binary,
    )
    return result.stdout


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def review_paths(value: str) -> list[str]:
    """解析 manifest/claim 中的分号路径，并移除 EXCERPT 说明。"""
    paths: list[str] = []
    for raw in value.split(";"):
        cleaned = re.sub(r"\s+\((?:EXCERPT|FULL_TEXT)[^)]*\)\s*$", "", raw.strip())
        if not cleaned:
            continue
        path = PurePosixPath(cleaned)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError(f"不安全的 review path: {cleaned}")
        paths.append(path.as_posix())
    return paths


def repo_path(review_path: str) -> str:
    return f"{OUT_REPO}/{review_path}"


def index_paths() -> set[str]:
    output = git("ls-files", "-z", "--", OUT_REPO, binary=True)
    assert isinstance(output, bytes)
    return {item.decode("utf-8") for item in output.split(b"\0") if item}


def commit_paths(commit: str) -> set[str]:
    output = git("ls-tree", "-r", "--name-only", commit, "--", OUT_REPO)
    assert isinstance(output, str)
    return {line for line in output.splitlines() if line}


def check_reachable(
    paths: set[str], published: set[str], claims: set[str], label: str,
    errors: list[str], object_spec: str,
) -> None:
    missing_published = sorted(repo_path(path) for path in published if repo_path(path) not in paths)
    missing_claims = sorted(repo_path(path) for path in claims if repo_path(path) not in paths)
    if missing_published:
        errors.append(f"{label} 缺少 {len(missing_published)} 个 FULL_TEXT/EXCERPT review_path")
    if missing_claims:
        errors.append(f"{label} 缺少 {len(missing_claims)} 个 claim evidence_path")
    required_paths = {repo_path(p) for p in published | claims}
    for path in sorted(required_paths & paths):
        result = subprocess.run(
            ["git", "cat-file", "-e", f"{object_spec}:{path}"],
            cwd=REPO, capture_output=True,
        )
        if result.returncode:
            errors.append(f"{label} blob 不可读: {path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--remote-ref",
        help="额外核验远端分支，例如 origin/knowledge/local-codex-extraction",
    )
    parser.add_argument(
        "--expected-commit",
        help="远端分支必须精确指向的 commit；默认使用当前 HEAD",
    )
    parser.add_argument("--no-write", action="store_true", help="只打印结果，不改写 QA 报告")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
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

    try:
        published = {
            path
            for row in source if row["publication_status"] in {"FULL_TEXT", "EXCERPT"}
            for path in review_paths(row["review_path"])
        }
        claim_evidence = {
            path for row in claims for path in review_paths(row["evidence_path"])
        }
    except ValueError as exc:
        errors.append(str(exc))
        published, claim_evidence = set(), set()

    local_runs = {
        path.relative_to(REPO).as_posix()
        for path in (OUT / "runs").rglob("*") if path.is_file()
    }
    tracked = index_paths()
    tracked_runs = {path for path in tracked if path.startswith(f"{RUNS_REPO}/")}
    if len(local_runs) != EXPECTED_RUN_FILES:
        errors.append(f"本地 runs 文件数 {len(local_runs)}，预期 {EXPECTED_RUN_FILES}")
    if tracked_runs != local_runs:
        errors.append(
            f"Git index runs 与本地交付不一致：tracked={len(tracked_runs)} local={len(local_runs)}"
        )
    check_reachable(tracked, published, claim_evidence, "Git index", errors, "")

    remote_sha = "未请求"
    remote_runs = "未请求"
    qa_scope = "INDEX"
    if args.remote_ref:
        qa_scope = "REMOTE"
        if "/" not in args.remote_ref:
            errors.append("--remote-ref 必须是 <remote>/<branch>")
        else:
            remote, branch = args.remote_ref.split("/", 1)
            output = git("ls-remote", "--heads", remote, f"refs/heads/{branch}")
            assert isinstance(output, str)
            matches = [line.split()[0] for line in output.splitlines() if line.strip()]
            if len(matches) != 1:
                errors.append(f"远端分支不可唯一解析: {args.remote_ref}")
            else:
                remote_sha = matches[0]
                expected = args.expected_commit or str(git("rev-parse", "HEAD")).strip()
                if remote_sha != expected:
                    errors.append(f"远端 SHA {remote_sha} != expected {expected}")
                remote_tree = commit_paths(remote_sha)
                remote_run_paths = {p for p in remote_tree if p.startswith(f"{RUNS_REPO}/")}
                remote_runs = str(len(remote_run_paths))
                if remote_run_paths != local_runs:
                    errors.append(
                        f"远端 commit-tree runs 与本地交付不一致：remote={len(remote_run_paths)} local={len(local_runs)}"
                    )
                check_reachable(
                    remote_tree, published, claim_evidence,
                    "远端 commit tree", errors, remote_sha,
                )

    status = Counter(r["publication_status"] for r in source)
    largest = sorted(((p.stat().st_size, str(p.relative_to(OUT))) for p in files), reverse=True)[:10]
    redacted_chunks = sum(int(r["redacted_secret_matches"]) > 0 for r in session)
    redaction_matches = sum(int(r["redacted_secret_matches"]) for r in session)
    result_status = f"PASS_{qa_scope}" if not errors else "FAIL"
    report = f"""# Stage G 独立 QA

状态：**{result_status}**。

## 结构与来源

- source manifest：`{len(source)}` 行，唯一 source ID `{len(source_ids)}`。
- publication status：`{dict(status)}`；需从 Git 读取的 review paths：`{len(published)}`。
- sessions：Stage F marker match `52`，Stage G 排除其他项目 cwd 假阳性 `5`，实际发布 `{len(session_ids)}` 个 source、`{len(session)}` 个 chunks；chunk hash mismatch `{bad_hash}`，无效 JSONL 行 `{bad_json}`。
- claim matrix：`{len(claims)}` 条；需从 Git 读取的 evidence paths：`{len(claim_evidence)}`。
- runs：本地 `{len(local_runs)}`，Git index `{len(tracked_runs)}`，远端 commit tree `{remote_runs}`。

## Git 可达性门禁

- 本次 QA scope：`{qa_scope}`。
- Git index 中每个 FULL_TEXT/EXCERPT `review_path` 与 claim `evidence_path` 均要求存在且 blob 可读。
- 远端分支：`{args.remote_ref or '未请求'}`；远端 SHA：`{remote_sha}`。
- `PASS_INDEX` 只允许提交前使用；交付完成必须另行取得 `PASS_REMOTE`。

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
        report += "## 结论边界\n\n此 PASS 证明所列 scope 下的 Git 对象可达性、交付结构、来源分母、文本/哈希一致性与高风险秘密模式检查通过；不证明历史实验已重现、学习结论已验收或缺失证据不存在。\n"
    if not args.no_write:
        (OUT / "00_INDEPENDENT_QA.md").write_text(report, encoding="utf-8")
    print(json.dumps({
        "status": result_status, "errors": errors, "sources": len(source),
        "sessions": len(session_ids), "chunks": len(session), "files": len(files),
        "local_runs": len(local_runs), "tracked_runs": len(tracked_runs),
        "remote_runs": remote_runs, "remote_sha": remote_sha,
        "secret_hits": dict(secret_hits),
    }, ensure_ascii=False))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
