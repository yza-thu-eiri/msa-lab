"""索引 G1 产生的 Triton cache；纯标准库，可在 G0 用模拟目录测试。"""

from __future__ import annotations

import argparse
from pathlib import Path

from capture_lib import sha256_file, source_identity, write_json


KINDS = {
    ".ttir": "ttir", ".ttgir": "ttgir", ".llir": "llir", ".ptx": "ptx",
    ".cubin": "cubin", ".sass": "sass", ".json": "metadata",
}


def build_index(cache_dir: Path, repo_root: Path, sources: list[str]) -> dict[str, object]:
    artifacts = []
    unique: dict[str, dict[str, object]] = {}
    if cache_dir.exists():
        for path in sorted(p for p in cache_dir.rglob("*") if p.is_file()):
            digest = sha256_file(path)
            record = {
                "path": str(path.relative_to(cache_dir)), "bytes": path.stat().st_size,
                "sha256": digest, "kind": KINDS.get(path.suffix.lower(), "other"),
            }
            artifacts.append(record)
            unique.setdefault(digest, record)
    return {
        "cache_root": str(cache_dir),
        "sources": source_identity(repo_root, sources),
        "artifacts": artifacts,
        "unique_artifacts_by_sha256": list(unique.values()),
        "deduplicated_count": len(unique),
        "observed_not_expected": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source", action="append", default=[])
    args = parser.parse_args()
    write_json(args.output, build_index(args.cache_dir, args.repo_root, args.source))


if __name__ == "__main__":
    main()
