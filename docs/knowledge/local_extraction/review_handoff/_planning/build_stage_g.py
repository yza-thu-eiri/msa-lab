#!/usr/bin/env python3
"""从 Stage 0–F 已有结果组装 Stage G；只读原始来源，不重跑实验。"""

from __future__ import annotations

import csv
import ctypes
import ctypes.util
import hashlib
import json
import re
import shutil
from pathlib import Path


REPO = Path("/home/ziang/src/work/msa_lab_seed_v0.2/msa_lab_seed_v0_2")
PRIVATE = Path("/home/ziang/.local/share/msa_lab_private/msa_local_evidence_export_20261031")
OUT = REPO / "docs/knowledge/local_extraction/review_handoff"
SESSION_ROOTS = {
    "CODEX_SESSIONS": Path("/home/ziang/.codex/sessions"),
    "CODEX_ARCHIVED_SESSIONS": Path("/home/ziang/.codex/archived_sessions"),
}
ALIAS_ROOTS = {
    "TASK_REPO_RUNS": REPO / "runs",
    "TASK_REPO_EVIDENCE": REPO / "evidence",
}
CHUNK_LIMIT = 400_000
W04_WINDOWS = {
    "R4": {
        "alias": "TASK_REPO_RUNS/c06_b25_frozen_main_lr_sweep/fixed_batch_index_lr_1x_formal/metrics.jsonl",
        "source_sha256": "013ab44863467475abb725284ee659e502dd7cfd14fd1115b85116cae68e289c",
        "lower_exclusive": 198100,
        "endpoint_inclusive": 218100,
    },
    "R5": {
        "alias": "TASK_REPO_RUNS/c06_b25_frozen_main_lr_sweep/fixed_batch_index_lr_0p1x_decay/metrics.jsonl",
        "source_sha256": "ec067aa95f15fafd6f4a8d4dd7f25424bf31a9a36dcee54541042d1e9f52a028",
        "lower_exclusive": 271740,
        "endpoint_inclusive": 291740,
    },
    "R8": {
        "alias": "TASK_REPO_RUNS/c06_b25_frozen_main_lr_sweep/fixed_pool32_microbatch8_index_lr_1x/metrics.jsonl",
        "source_sha256": "62ab9748462fa8c014e31a34de4f44b45b036077f89187706406538399645ce1",
        "lower_exclusive": 358000,
        "endpoint_inclusive": 378000,
    },
}


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, data: list[dict[str, str]], fields: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = list(data[0])
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)


class Zstd:
    def __init__(self) -> None:
        name = ctypes.util.find_library("zstd")
        if not name:
            raise RuntimeError("libzstd not found")
        self.lib = ctypes.CDLL(name)
        self.lib.ZSTD_getFrameContentSize.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        self.lib.ZSTD_getFrameContentSize.restype = ctypes.c_ulonglong
        self.lib.ZSTD_decompress.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t]
        self.lib.ZSTD_decompress.restype = ctypes.c_size_t
        self.lib.ZSTD_isError.argtypes = [ctypes.c_size_t]
        self.lib.ZSTD_isError.restype = ctypes.c_uint

    def decompress(self, source: bytes) -> bytes:
        source_buffer = ctypes.create_string_buffer(source)
        size = self.lib.ZSTD_getFrameContentSize(source_buffer, len(source))
        if size >= (1 << 64) - 2:
            raise RuntimeError("invalid or unknown-size zstd frame")
        target = ctypes.create_string_buffer(size)
        written = self.lib.ZSTD_decompress(target, size, source_buffer, len(source))
        if self.lib.ZSTD_isError(written):
            raise RuntimeError("zstd decompression failed")
        return target.raw[:written]


SECRET_PATTERNS = [
    (re.compile(rb"github_pat_[A-Za-z0-9_]{20,}"), b"REDACTED_SECRET"),
    (re.compile(rb"gh[pousr]_[A-Za-z0-9_]{20,}"), b"REDACTED_SECRET"),
    (re.compile(rb"sk-[A-Za-z0-9_-]{20,}"), b"REDACTED_SECRET"),
    (re.compile(rb"AKIA[0-9A-Z]{16}"), b"REDACTED_SECRET"),
    (re.compile(rb"AIza[0-9A-Za-z_-]{30,}"), b"REDACTED_SECRET"),
    (re.compile(rb"xox[baprs]-[0-9A-Za-z-]{20,}"), b"REDACTED_SECRET"),
    (re.compile(rb"eyJ[A-Za-z0-9_-]{10,}\\.eyJ[A-Za-z0-9_-]{10,}\\.[A-Za-z0-9_-]{10,}"), b"REDACTED_SECRET"),
    (re.compile(rb"(?i)(authorization\\?\"?\s*[:=]\s*\\?\"?bearer\s+)[A-Za-z0-9._~+/=-]{12,}"), rb"\1REDACTED_SECRET"),
    (re.compile(rb"(?i)(authorization\\?\"?\s*[:=]\s*\\?\"?basic\s+)[A-Za-z0-9+/=]{12,}"), rb"\1REDACTED_SECRET"),
    (re.compile(rb"(?i)((?:api[_-]?key|access[_-]?token|refresh[_-]?token|password|passwd|cookie)\\?\"?\s*[:=]\s*\\?\"?)[^\"\\\s,}]{8,}"), rb"\1REDACTED_SECRET"),
    (re.compile(rb"(?i)([?&](?:token|access_token|api_key|key)=)[^&\\\"\\s]{8,}"), rb"\1REDACTED_SECRET"),
    (re.compile(rb"-----BEGIN (?:OPENSSH|RSA|EC|DSA) PRIVATE KEY-----.*?-----END (?:OPENSSH|RSA|EC|DSA) PRIVATE KEY-----", re.S), b"REDACTED_SECRET_PRIVATE_KEY"),
]


def redact(data: bytes) -> tuple[bytes, int]:
    count = 0
    for pattern, replacement in SECRET_PATTERNS:
        data, n = pattern.subn(replacement, data)
        count += n
    return data, count


def resolve_session(alias: str) -> Path:
    root, rel = alias.split("/", 1)
    return SESSION_ROOTS[root] / rel


def resolve_artifact(alias: str) -> Path | None:
    root, rel = alias.split("/", 1)
    base = ALIAS_ROOTS.get(root)
    return base / rel if base else None


def session_chunks(cross: list[dict[str, str]]) -> tuple[list[dict[str, str]], dict[str, str], dict[str, str], int]:
    index = rows(PRIVATE / "W09/W09_CODEX_SESSION_TECHNICAL_INDEX.md.csv")
    recovery = {r["session_alias"]: r for r in rows(PRIVATE / "W09/W09_CODEX_SESSION_RECOVERY.csv")}
    by_alias = {r["actual_alias"]: r for r in cross}
    decoder = Zstd()
    manifest: list[dict[str, str]] = []
    publication: dict[str, str] = {}
    excluded_sessions: dict[str, str] = {}
    total_redactions = 0
    target = OUT / "sessions"
    target.mkdir(parents=True, exist_ok=True)
    for old in target.iterdir():
        if old.is_file():
            old.unlink()
    for item in index:
        if item["status"] not in {"READABLE_INDEXED", "READABLE_DECODED_INDEXED"}:
            continue
        alias = item["session_alias"]
        source = resolve_session(alias).read_bytes()
        current_file_sha = sha(source)
        decoded = decoder.decompress(source) if alias.endswith(".zst") else source
        expected_decoded = recovery.get(alias, {}).get("decoded_sha256") or item.get("content_sha256", "")
        if expected_decoded and sha(decoded) != expected_decoded:
            # 活跃 JSONL 是 append-only；冻结到 Stage F 已核验的精确前缀，避免纳入本轮新增会话。
            if alias.endswith(".zst"):
                raise RuntimeError(f"decoded hash mismatch: {alias}")
            prefix = b""
            matched = False
            for line in decoded.splitlines(keepends=True):
                prefix += line
                if sha(prefix) == expected_decoded:
                    decoded = prefix
                    matched = True
                    break
            if not matched:
                raise RuntimeError(f"no Stage F prefix hash match: {alias}")
        original_sha = sha(decoded) if not alias.endswith(".zst") else current_file_sha
        raw_lines = decoded.splitlines(keepends=True)
        parsed = [json.loads(line) for line in raw_lines if line.strip(b"\x00\r\n")]
        meta = next((record.get("payload", {}) for record in parsed if record.get("type") == "session_meta"), {})
        cwd = str(meta.get("cwd", ""))
        if not ("msa_lab_seed_v0.2" in cwd or "msa_lab_seed_v0_2" in cwd or cwd.endswith("/msa-lab")):
            excluded_sessions[alias] = f"Stage F marker match rejected at publication: session_meta.cwd={cwd or 'UNKNOWN'} is outside MSA project"
            continue
        valid: list[tuple[int, bytes]] = []
        skipped: list[int] = []
        excluded_types: dict[str, int] = {}
        for line_number, line in enumerate(raw_lines, 1):
            if line.rstrip(b"\r\n") and not line.rstrip(b"\r\n").strip(b"\x00"):
                skipped.append(line_number)
                continue
            if not line.strip():
                continue
            record = json.loads(line)
            record_type = str(record.get("type", ""))
            if re.search(rb"TNBC|/mnt/e/Git Repo", line, re.I):
                excluded_types["unrelated_project_marker"] = excluded_types.get("unrelated_project_marker", 0) + 1
                continue
            keep = record_type == "session_meta"
            if record_type == "response_item":
                payload = record.get("payload")
                if isinstance(payload, dict):
                    payload_type = str(payload.get("type", ""))
                    role = str(payload.get("role", ""))
                    keep = payload_type in {
                        "function_call", "function_call_output", "custom_tool_call",
                        "custom_tool_call_output", "web_search_call", "computer_tool_call",
                        "computer_tool_call_output",
                    } or (payload_type == "message" and role in {"user", "assistant"})
            if keep:
                valid.append((line_number, line))
            else:
                excluded_types[record_type] = excluded_types.get(record_type, 0) + 1
        source_id = by_alias[alias]["source_id"]
        session_id = Path(alias).name.replace(".jsonl.zst", "").replace(".jsonl", "")
        # 先逐行遮盖，再分块。超大单行按 UTF-8 边界切成可重组的 raw fragments，
        # 避免 GitHub 出现数 MB 的不可读单行文件，同时不改写其字节顺序。
        prepared: list[tuple[int, bytes, int]] = []
        for line_number, line in valid:
            safe_line, line_redactions = redact(line)
            prepared.append((line_number, safe_line, line_redactions))
        chunks: list[dict[str, object]] = []
        current: list[tuple[int, bytes, int]] = []
        size = 0

        def flush() -> None:
            nonlocal current, size
            if current:
                chunks.append({"entries": current, "fragment_index": 0, "fragment_count": 0, "format": "JSONL"})
                current = []
                size = 0

        for line_number, line, line_redactions in prepared:
            if len(line) <= CHUNK_LIMIT:
                if current and size + len(line) > CHUNK_LIMIT:
                    flush()
                current.append((line_number, line, line_redactions))
                size += len(line)
                continue
            flush()
            fragments: list[bytes] = []
            start = 0
            while start < len(line):
                end = min(start + CHUNK_LIMIT, len(line))
                while end > start:
                    try:
                        line[start:end].decode("utf-8")
                        break
                    except UnicodeDecodeError:
                        end -= 1
                if end == start:
                    raise RuntimeError(f"unable to split UTF-8 line {line_number}: {alias}")
                fragments.append(line[start:end])
                start = end
            for fragment_index, fragment in enumerate(fragments, 1):
                chunks.append({
                    "entries": [(line_number, fragment, line_redactions if fragment_index == 1 else 0)],
                    "fragment_index": fragment_index,
                    "fragment_count": len(fragments),
                    "format": "RAW_JSONL_LINE_FRAGMENT",
                })
        flush()
        paths = []
        for part, chunk_info in enumerate(chunks, 1):
            chunk = chunk_info["entries"]
            assert isinstance(chunk, list)
            body = b"".join(line for _, line, _ in chunk)
            redactions = sum(count for _, _, count in chunk)
            total_redactions += redactions
            extension = "jsonl" if chunk_info["format"] == "JSONL" else "txt"
            name = f"{source_id}_{session_id}_part{part:03d}.{extension}"
            path = target / name
            path.write_bytes(body)
            paths.append(f"sessions/{name}")
            manifest.append({
                "source_id": source_id,
                "session_alias": alias,
                "time_locator": item["time_locator"],
                "chunk_index": str(part),
                "chunk_count": str(len(chunks)),
                "source_line_start": str(chunk[0][0]),
                "source_line_end": str(chunk[-1][0]),
                "chunk_lines": str(len(chunk)),
                "content_format": str(chunk_info["format"]),
                "record_fragment_index": str(chunk_info["fragment_index"]),
                "record_fragment_count": str(chunk_info["fragment_count"]),
                "original_source_sha256": original_sha,
                "current_file_sha256": current_file_sha,
                "decoded_sha256": sha(decoded),
                "chunk_sha256": sha(body),
                "chunk_bytes": str(len(body)),
                "redacted_secret_matches": str(redactions),
                "nul_padding_lines_skipped": ";".join(map(str, skipped)),
                "selection_policy": "EXCERPT: session_meta + user/assistant/tool response_item records",
                "excluded_record_types": ";".join(f"{key}:{value}" for key, value in sorted(excluded_types.items())),
                "review_path": f"sessions/{name}",
            })
        publication[alias] = ";".join(paths)
    write_csv(target / "MANIFEST.csv", manifest)
    return manifest, publication, excluded_sessions, total_redactions


def copy_private_reports() -> None:
    mapping = {
        "W01": "W01", "W03": "W03", "W04": "W04", "W05": "W05", "W06": "W06", "W08": "W08", "W09": "W09"
    }
    base = OUT / "workstreams/supporting_reports"
    for source_name, target_name in mapping.items():
        source = PRIVATE / source_name
        target = base / target_name
        target.mkdir(parents=True, exist_ok=True)
        for path in source.iterdir():
            if path.is_file() and path.suffix.lower() in {".md", ".csv"}:
                content = path.read_text(encoding="utf-8").replace("\r\n", "\n").rstrip() + "\n"
                (target / path.name).write_text(content, encoding="utf-8")
    for name in ["00_MASTER_SUMMARY.md", "00_SOURCE_CONFLICTS_AND_LIMITATIONS.md", "00_EXTRACTION_QA.md", "00_MASTER_SCAN_MANIFEST.md"]:
        content = (PRIVATE / name).read_text(encoding="utf-8").replace("\r\n", "\n").rstrip() + "\n"
        (base / name).write_text(content, encoding="utf-8")


def copy_runs(catalog: list[dict[str, str]]) -> dict[str, str]:
    publication: dict[str, str] = {}
    for row in catalog:
        ws = row["workstream"]
        if ws not in {"W04", "W05", "W06"}:
            continue
        alias = row["actual_alias"]
        source = resolve_artifact(alias)
        if source is None or not source.is_file():
            continue
        suffix = source.suffix.lower()
        size = source.stat().st_size
        allowed = suffix in {".json", ".jsonl", ".csv", ".md", ".log"} and size <= 500_000
        if allowed:
            rel = Path(*Path(alias).parts[1:])
            target = OUT / "runs" / ws / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            data, _ = redact(source.read_bytes())
            data = data.replace(b"\r\n", b"\n")
            target.write_bytes(data)
            publication[alias] = str(target.relative_to(OUT))
    publication.update(export_w04_windows())
    # W05 大表提供首末各 100 行的可读审查切片；完整表保留 INDEX_ONLY + hash。
    for row in catalog:
        if row["workstream"] != "W05" or not row["actual_alias"].endswith(".csv") or int(row["size"]) <= 500_000:
            continue
        source = resolve_artifact(row["actual_alias"])
        assert source is not None
        lines = source.read_text(encoding="utf-8").splitlines()
        excerpt = lines[:101] + (["# EXCERPT_GAP"] if len(lines) > 201 else []) + lines[-100:]
        target = OUT / "runs/W05/excerpts" / (source.stem + "_head100_tail100.csv")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("\n".join(excerpt) + "\n", encoding="utf-8")
        publication[row["actual_alias"]] = str(target.relative_to(OUT)) + " (EXCERPT head100+tail100)"
    return publication


def export_w04_windows() -> dict[str, str]:
    """只从已冻结原日志导出三条 W04 末 20k 窗口，不改写原 JSONL 行。"""
    publication: dict[str, str] = {}
    for spec in W04_WINDOWS.values():
        alias = str(spec["alias"])
        source = resolve_artifact(alias)
        if source is None or not source.is_file():
            raise RuntimeError(f"W04 原始 metrics 不可读: {alias}")
        source_bytes = source.read_bytes()
        if sha(source_bytes) != spec["source_sha256"]:
            raise RuntimeError(f"W04 原始 metrics SHA 变化: {alias}")
        kept: list[bytes] = []
        for line in source_bytes.splitlines(keepends=True):
            if not line.strip():
                continue
            record = json.loads(line)
            step = int(record["global_step"])
            if int(spec["lower_exclusive"]) < step <= int(spec["endpoint_inclusive"]):
                kept.append(line)
        if not kept:
            raise RuntimeError(f"W04 末窗导出为空: {alias}")
        target = OUT / "runs/W04" / Path(*Path(alias).parts[1:]).with_name("metrics_last20k.jsonl")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"".join(kept))
        publication[alias] = (
            str(target.relative_to(OUT))
            + f" (EXCERPT global_step>{spec['lower_exclusive']} and <= {spec['endpoint_inclusive']})"
        )
    return publication


def build_source_manifest(cross: list[dict[str, str]], catalog: list[dict[str, str]], publication: dict[str, str], excluded_sessions: dict[str, str]) -> None:
    meta = {r["source_id"]: r for r in catalog}
    data = []
    for row in cross:
        m = meta.get(row["source_id"], {})
        review_path = publication.get(row["actual_alias"], "")
        if review_path:
            status = "EXCERPT" if row["actual_alias"].endswith((".jsonl", ".jsonl.zst")) else ("EXCERPT" if "EXCERPT" in review_path else "FULL_TEXT")
            reason = ""
        else:
            status = "INDEX_ONLY"
            suffix = Path(row["actual_alias"]).suffix.lower()
            reason = excluded_sessions.get(row["actual_alias"], "")
            if not reason:
                reason = "binary checkpoint/trace or source not required for current reviewer claim" if suffix in {".pt", ".pth", ".png"} else "catalogued source not selected for Stage G bytes; hash/provenance retained"
        data.append({
            **row,
            "logical_id": m.get("logical_id", "session source"),
            "size": m.get("size", ""),
            "sha256_expected": m.get("sha256_expected", ""),
            "sha256_actual": m.get("sha256_actual", row.get("artifact_sha", "")),
            "git_commit_reported": m.get("git_commit_reported", ""),
            "step_range": m.get("step_range", ""),
            "dtype_eval_contract": m.get("dtype_eval_contract", ""),
            "publication_status": status,
            "review_path": review_path,
            "index_only_reason": reason,
        })
    write_csv(OUT / "00_SOURCE_MANIFEST.csv", data)


def source_for(catalog: list[dict[str, str]], suffix: str) -> dict[str, str]:
    matches = [r for r in catalog if r["actual_alias"].endswith(suffix)]
    if len(matches) != 1:
        raise RuntimeError(f"expected one source for {suffix}, got {len(matches)}")
    return matches[0]


def build_claims(catalog: list[dict[str, str]], cross: list[dict[str, str]], session_pub: dict[str, str], run_pub: dict[str, str]) -> None:
    by_alias = {r["actual_alias"]: r for r in cross}
    claims = []
    def add(claim_id: str, work: str, claim: str, alias: str, locator: str, level: str, method: str, support: str, limits: str, owner: str = "mixed/see workstream"):
        src = by_alias.get(alias) or source_for(catalog, alias)
        path = session_pub.get(alias) or run_pub.get(alias, "")
        claims.append({"claim_id": claim_id, "workstream": work, "claim": claim, "source_id": src["source_id"], "evidence_path": path, "precise_locator": locator, "owner": owner, "evidence_level": level, "calculation_method": method, "support_degree": support, "limitations_or_counterevidence": limits})
    add("CLM-W01-01","W01","C02 A–E 是 learner-led；局部 Codex edits 有明确授权","CODEX_SESSIONS/2026/08/01/rollout-2026-08-01T20-18-46-019fbd43-3552-75c2-8516-c7801fccdd42.jsonl.zst","source lines/user ordinals 4–30; authorization 8/14/21","SESSION_VERBATIM","direct user/tool sequence + Git diff","direct","later broad restore boundary仍需 hunk-level 判断","learner + Codex")
    add("CLM-W01-02","W01","C03 selected-token 路径由 learner 构造，closure refinement 明确授权","CODEX_SESSIONS/2026/08/02/rollout-2026-08-02T10-51-41-019fc062-628b-7070-9718-88fb822f3caf.jsonl.zst","source lines/user ordinals 3–33","SESSION_VERBATIM","direct user/tool sequence","direct","未把未连接到 tool event 的 hunks 归为 learner","learner + Codex")
    add("CLM-W03-01","W03","C04 A–E learner-led；F stable KL/reduction 在 ordinal 1403 明确委托 Codex","CODEX_SESSIONS/2026/09/14/rollout-2026-09-14T22-49-02-01a09e99-7bf7-7dc3-a1e8-698f71314ef6_01a0a064-976f-79c2-b86b-311642432840.jsonl.zst","source line/ordinal 1403 and surrounding user→assistant→tool sequence","SESSION_VERBATIM","direct authorization + patch/tool output","direct","final source mixed authorship","learner + Codex")
    add("CLM-W04-01","W04","R4 formal 末 20k train KL mean=0.2047992634（1000 点）","TASK_REPO_RUNS/c06_b25_frozen_main_lr_sweep/fixed_batch_index_lr_1x_formal/metrics.jsonl","global_step (198100, 218100]；见 W04_LOCAL_EVIDENCE.csv","RECOMPUTED_FROM_LOG","筛 global_step>198100 的 train routing_kl，population mean/std","direct","bf16、fixed32；不代表硬件性能")
    add("CLM-W04-02","W04","R5 末 20k train KL mean=0.2047722404，且无 final checkpoint","TASK_REPO_RUNS/c06_b25_frozen_main_lr_sweep/fixed_batch_index_lr_0p1x_decay/metrics.jsonl","global_step (271740, 291740]；1000 train points","RECOMPUTED_FROM_LOG","原 JSONL window 聚合","direct","退出原因未观察；last regular checkpoint=290000")
    add("CLM-W04-03","W04","R8 full-pool 末窗 KL mean=0.2047953264（200 点）","TASK_REPO_RUNS/c06_b25_frozen_main_lr_sweep/fixed_pool32_microbatch8_index_lr_1x/metrics.jsonl","global_step (358000, 378000]；fixed_train_pool_routing_kl","RECOMPUTED_FROM_LOG","只聚合 full-pool 字段","direct","普通 train KL 仅 D 组，不可冒充 full-pool")
    add("CLM-W05-01","W05","S1 token effects 为 83,616 行、top-1 changed=3,951","TASK_REPO_RUNS/c06_c_historical_paired_audit/layer1_step50000_token_effects_summary.json","whole JSON","RECOMPUTED_FROM_LOG","summary 与 raw row count 对照","direct","大表仅交 head/tail 切片；完整 hash/index 保留")
    add("CLM-W05-02","W05","Router/Oracle mean Coverage=0.957630813/0.962351322","TASK_REPO_RUNS/c06_c_historical_paired_audit/layer1_step50000_oracle_selection.json","whole JSON；83,616 tokens×2 groups","RECOMPUTED_FROM_LOG","原 aggregate + raw table audit","direct","不是 NTP-loss 上界")
    add("CLM-W05-03","W05","trajectory5 与 stage100 是不同 run；20005–20100 各 20 点","TASK_REPO_RUNS/c06_d_review_trajectory5/support_trajectory.json","whole JSON","HASH_VERIFIED","manifest/trajectory identity audit","direct","preliminary/formal 是同 trajectory 的不同分析格式")
    add("CLM-W06-01","W06","population audit 7 checkpoints×4 batches=28/28 可读 JSON","TASK_REPO_RUNS/c07_prepared/population_interaction_summary.json","summary + runs/W06/c07_population_interaction/*/batch_*.json","RECOMPUTED_FROM_LOG","逐 batch JSON 与 summary 分母对照","direct","历史 GPU 产物；本轮未重跑")
    add("CLM-W06-02","W06","SF→SS 与 FS→SS 使用不同 switch/horizon，不能混算","TASK_REPO_RUNS/c07_prepared/schedule_analysis.json","whole JSON；SF 20010→20100，FS 20100→20200","RECOMPUTED_FROM_LOG","schedule manifest + endpoint comparison","direct","FP32 training-loop 与 standalone BF16 分开")
    add("CLM-W06-03","W06","SIGILL direct failure log 与 Gate 77-test stdout 未找到","TASK_REPO_RUNS/c07_sigill_repro.7LDgyT/batch_0.json","whole JSON","OBSERVED_LOCAL","成功重放文件存在性检查","counterevidence/limit","batch_0.json 是成功重放，不能冒充失败日志")
    write_csv(OUT / "00_CLAIM_EVIDENCE_MATRIX.csv", claims)


WORKSTREAM_TEXT = {
"W01_P1_LEARNING.md": """# W01 · Phase 1 学习与实现归属\n\n事实：恢复会话直接支持 learner 在 C01、C02 A–E、C03 selected-token path 与 benchmark/profiler 中的实质参与；Codex 的明确授权 edits、closure refinements 与 scaffold 仍归 Codex。C02 broad restore 只能表述为 mixed/hunk-level permission boundary。\n\n机制与证据：逐事件见 [LEARNING_EVENTS](supporting_reports/W01/LEARNING_EVENTS.md)，原会话可从 [session manifest](../sessions/MANIFEST.csv) 按 source ID 和 ordinal 定位；关键主张见 [claim matrix](../00_CLAIM_EVIDENCE_MATRIX.csv)。\n\n不能证明：通过 gate 或当场解释不等于跨周无提示保持；未连接到会话 patch/tool event 的 hunks 不做 person-level 归属。\n""",
"W02_INDEX_SELECTION_LEARNING.md": """# W02 · Index / Selection 学习链\n\n事实：2026-09-06/09-08 会话覆盖 BlockMax、invalid mask/valid count、stable tie、sentinel、Parameter ownership 与 `block_ids` consumer boundary。\n\n证据：原会话全文见 [sessions](../sessions/MANIFEST.csv)，Stage F 路由摘要见 [W08 supplement](supporting_reports/W08/W08_LOCAL_CODEX_EVENT_SUPPLEMENT.md)。\n\n不能证明：有 Codex scaffold/refinement 的代码不能仅由最终 commit author 归为 learner；本轮未重跑 C01–C03 tests。\n""",
"W03_KL_RESUME_LEARNING.md": """# W03 · Routing KL、FULL/SPARSE 与 exact resume\n\n事实：C04 A–E learner-led，F stable KL/reduction 在原会话中明确委托 Codex；C05 的 mode authority 与数据流由 learner 参与推导，control-flow refactor 和大量 exact-resume test scaffold 由 Codex 在授权后实现。\n\n证据：[patch audit](supporting_reports/W03/W03_LOCAL_LEARNER_PATCH_AUDIT.md)、[source inventory](supporting_reports/W03/W03_LOCAL_SOURCE_INVENTORY.md)、[原会话 manifest](../sessions/MANIFEST.csv)。原会话包含 focused/full pytest tool outputs、一次中间 full-suite failure 与后续成功。\n\n不能证明：历史 test output 不是本轮重跑；最终文件为 mixed authorship。\n""",
"W04_ROUTER_FITTING.md": """# W04 · Router fitting R0–R8\n\n事实：10 组 run 的 config/manifest/log 已审计；R4/R5/R8 的末窗聚合分别保留原始 JSONL window。R3 config seed 是 2026，源码规则导出 data seed 2027；R8 普通 train KL 与 full-pool KL 不混用。\n\n证据：[完整数值表](supporting_reports/W04/W04_LOCAL_EVIDENCE.csv)、[seed/fairness audit](supporting_reports/W04/W04_R3_SEED_AND_FAIRNESS_AUDIT.md)、[raw windows](../runs/W04/)。\n\n不能证明：R3 checkpoint generator state 本轮未加载；R5 退出原因未知；算法聚合不构成硬件性能结论。\n""",
"W05_FUNCTION_ORACLE.md": """# W05 · 功能损失、Oracle 与 C06-D\n\n事实：S1/S2/S3 的分母、cohort、odd flip、Coverage、forced-local 和两类训练 run 已分开核对。大表保留完整 source hash/index，并交付 aggregate JSON、完整小表和 head/tail 审查切片。\n\n证据：[source audit](supporting_reports/W05/W05_LOCAL_SOURCE_AUDIT.md)、[aggregate checks](supporting_reports/W05/W05_AGGREGATE_CHECKS.csv)、[raw/aggregate files](../runs/W05/)。\n\n不能证明：mass-Oracle 不是 NTP-loss 上界；forced/unforced 当前均值不外推为普遍定理；历史 dirty state 未恢复。\n""",
"W06_C07_GATE.md": """# W06 · C07 双层交互与 Gate\n\n事实：anchor/mode/intervention hash、SF/FS schedule、FP32/BF16 路径和 7×4 population 已分别审计；28 份 batch JSON 均交付。\n\n证据：[schedule/population audit](supporting_reports/W06/W06_SCHEDULE_AND_POPULATION_AUDIT.csv)、[raw JSON/manifest](../runs/W06/)。\n\n反证与限制：`c07_sigill_repro.../batch_0.json` 是成功重放，不是 SIGILL 失败原日志；Gate `77 passed` 没有可恢复 stdout，因此仍是 DOCUMENT_REPORTED。\n""",
"W07_PHASE3_COVERAGE.md": """# W07 · Phase 3 覆盖边界\n\n事实：10/30 transition session 可读；S01–S08 的当前依据主要是 Git/docs，未发现匹配的 S08 技术练习 session；S09/GPU-C01 实测产物未在授权 roots 中找到。\n\n证据：[session coverage](supporting_reports/W08/W08_LOCAL_SESSION_COVERAGE.md) 与 [global limitations](supporting_reports/00_SOURCE_CONFLICTS_AND_LIMITATIONS.md)。\n\n不能证明：课程讲义或 CURRENT_STATE 描述不能替代 S09 GPU 观测，也不能证明 C01 Gate 已完成。\n""",
"W08_SESSION_HISTORY.md": """# W08 · 本地 Codex 会话历史\n\n覆盖：61 个候选均已读取；Stage F marker 分类为 52 project-readable + 9 non-project。Stage G publication audit 进一步发现 5 个 `session_meta.cwd` 位于其他项目的假阳性，因此实际发布 47 个 MSA sessions 的精确 response-item extracts。`compacted`、system/developer 与强无关 marker records 被排除并计数。\n\n证据：[session manifest](../sessions/MANIFEST.csv)、[coverage report](supporting_reports/W08/W08_LOCAL_SESSION_COVERAGE.md)。原文角色保持 user/assistant/tool，不把 assistant summary 当 learner 发言。\n\n缺口：ChatGPT 网页导出未提供；本地 Codex sessions 不能冒充 GPT 网页对话。\n""",
"W09_PROVENANCE.md": """# W09 · 全局 provenance\n\n统一 Stage F 来源分母为 1577：1501 artifact、52 marker-classified SESSION_VERBATIM、9 decoded non-project、15 GIT_DIFF。Stage G publication 不改 source identity，但把 5 个其他项目 cwd 假阳性改为 INDEX_ONLY，并实际发布 47 个 MSA session extracts。[source manifest](../00_SOURCE_MANIFEST.csv) 保留全部 source ID、hash、状态和 publication decision。\n\n证据：[master scan manifest](supporting_reports/00_MASTER_SCAN_MANIFEST.md)、[QA](supporting_reports/00_EXTRACTION_QA.md)、[conflicts](supporting_reports/00_SOURCE_CONFLICTS_AND_LIMITATIONS.md)。\n\n边界：run manifest 的 Git SHA 不证明运行时 worktree clean；checkpoint 只做 bytes hash/stat，未加载；INDEX_ONLY 不表示来源不存在。\n""",
}


def write_workstreams() -> None:
    target = OUT / "workstreams"
    target.mkdir(parents=True, exist_ok=True)
    for name, content in WORKSTREAM_TEXT.items():
        (target / name).write_text(content, encoding="utf-8")


def write_readme(manifest: list[dict[str, str]], excluded_sessions: dict[str, str], redactions: int) -> None:
    chunk_bytes = sum(int(r["chunk_bytes"]) for r in manifest)
    published_sessions = len({r["source_id"] for r in manifest})
    text = f"""# Stage G · MSA 原始技术证据审查入口

本目录把 Stage 0–F 已读取的本地证据转换为 GitHub 可直接读取的交接层；本轮没有重跑训练、GPU、pytest 或修改原始 runs/sessions。

## 覆盖

- 全局 source catalog：**1577** 行，见 [00_SOURCE_MANIFEST.csv](00_SOURCE_MANIFEST.csv)。
- MSA Codex sessions：Stage F 曾按 marker 标为 52 个；Stage G 依据 `session_meta.cwd` 排除其中 **{len(excluded_sessions)}** 个其他项目假阳性，实际发布 **{published_sessions}** 个。保留按 source line 顺序排列的 `session_meta + user/assistant/tool response_item` 精确原文，分为 **{len(manifest)}** 个 UTF-8 chunks，共 **{chunk_bytes}** bytes，见 [sessions/MANIFEST.csv](sessions/MANIFEST.csv)。`compacted` 跨项目历史快照、system/developer context 与强无关项目 marker 记录明确排除并逐 session 计数。
- 自动秘密字段替换：**{redactions}** 个匹配；具体 chunk 行在 session manifest 登记。技术内容未做统一匿名化。
- 数值证据：W04 三个关键末窗原行、W05 aggregates/小表/大表切片、W06 28 份 population JSON 与 schedule/manifest，见 [runs/](runs/)。

## 审查路径

1. 从 [主张—证据矩阵](00_CLAIM_EVIDENCE_MATRIX.csv) 选择高价值主张。
2. 用 `source_id + precise_locator` 打开 [session manifest](sessions/MANIFEST.csv) 或 [runs](runs/)。
3. 在 [source manifest](00_SOURCE_MANIFEST.csv) 核对原 alias、SHA、evidence level 与 `FULL_TEXT / EXCERPT / INDEX_ONLY`。
4. 阅读 [独立 QA](00_INDEPENDENT_QA.md) 和 [历史冲突账本](workstreams/supporting_reports/00_SOURCE_CONFLICTS_AND_LIMITATIONS.md)，不要把缺失 stdout、不同 dtype/denominator/horizon 静默合并。

## Work 入口

- [W01 P1 learning](workstreams/W01_P1_LEARNING.md)
- [W02 Index/Selection](workstreams/W02_INDEX_SELECTION_LEARNING.md)
- [W03 KL/Resume](workstreams/W03_KL_RESUME_LEARNING.md)
- [W04 Router fitting](workstreams/W04_ROUTER_FITTING.md)
- [W05 Function/Oracle](workstreams/W05_FUNCTION_ORACLE.md)
- [W06 C07/Gate](workstreams/W06_C07_GATE.md)
- [W07 Phase 3 coverage](workstreams/W07_PHASE3_COVERAGE.md)
- [W08 Session history](workstreams/W08_SESSION_HISTORY.md)
- [W09 Provenance](workstreams/W09_PROVENANCE.md)

## 明确边界

- 9 个 Stage F 已判定不匹配 MSA 的 sessions 未上传；Stage G 另发现并排除 {len(excluded_sessions)} 个 cwd 位于其他项目的 marker 假阳性。已发布会话中的 `compacted` 跨项目历史快照、system/developer context 与强无关项目 marker 记录也未上传，并在 session/source manifest 登记 EXCERPT/INDEX_ONLY 边界。
- checkpoint、权重、完整数据集、GPU trace 和无必要的大型 token 表不上传 bytes；保留 hash、metadata、必要 aggregate 与切片。
- ChatGPT 网页完整导出未提供；本目录的 sessions 是本地 Codex 原始技术记录。
- PRIVATE 状态依据用户本轮确认和 Stage G 任务卡；本机缺少 `gh` CLI，未通过 GitHub API 重查 visibility。
"""
    (OUT / "README.md").write_text(text, encoding="utf-8")


def main() -> None:
    cross = rows(PRIVATE / "00_CROSS_WORKSTREAM_INDEX.csv")
    catalog = rows(PRIVATE / "W09/W09_ARTIFACT_CATALOG.csv")
    if len(cross) != 1577 or len({r['source_id'] for r in cross}) != 1577:
        raise RuntimeError("Stage F cross index denominator mismatch")
    manifest, session_pub, excluded_sessions, redactions = session_chunks(cross)
    copy_private_reports()
    run_pub = copy_runs(catalog)
    publication = {**session_pub, **run_pub}
    build_source_manifest(cross, catalog, publication, excluded_sessions)
    build_claims(catalog, cross, session_pub, run_pub)
    write_workstreams()
    write_readme(manifest, excluded_sessions, redactions)
    print(json.dumps({"sources": len(cross), "sessions": len({r['source_id'] for r in manifest}), "excluded_false_positive_sessions": len(excluded_sessions), "chunks": len(manifest), "session_bytes": sum(int(r['chunk_bytes']) for r in manifest), "redactions": redactions, "published_run_sources": len(run_pub)}, ensure_ascii=False))


if __name__ == "__main__":
    import sys

    if sys.argv[1:] == ["--w04-windows-only"]:
        print(json.dumps(export_w04_windows(), ensure_ascii=False, indent=2))
    elif sys.argv[1:]:
        raise SystemExit("仅支持 --w04-windows-only；无参数运行完整 Stage G builder")
    else:
        main()
