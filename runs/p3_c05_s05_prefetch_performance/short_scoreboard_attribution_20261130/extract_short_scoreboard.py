#!/usr/bin/env python3
"""离线审计 NCU Short Scoreboard 数据，并聚合 GUI 导出的 Producer Attribution。

本脚本不会启动 Kernel，也不会调用 NCU 采集。``audit`` 子命令只读取既有
``.ncu-rep``；``aggregate`` 子命令只读取 NCU GUI Source -> SASS 页导出的 CSV。

重要口径：

* ``smsp__pcsamp_warps_issue_stalled_short_scoreboard`` 是 consumer sampling；
* ``..._not_issued`` 仍是 consumer sampling；
* 只有 GUI 导出中明确标为 ``Attributed Stalls`` 且属于 Short Scoreboard 的列，
  才能作为 producer attribution 输入。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import shutil
import subprocess
import sys
from collections import defaultdict
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Iterable


CONSUMER_ALL = "smsp__pcsamp_warps_issue_stalled_short_scoreboard"
CONSUMER_NOT_ISSUED = (
    "smsp__pcsamp_warps_issue_stalled_short_scoreboard_not_issued"
)
PRODUCER_CATEGORIES = ("LDS", "STS", "SHFL", "MUFU", "BAR", "LDG", "Other")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ncu_version() -> tuple[str | None, str | None]:
    executable = shutil.which("ncu")
    if executable is None:
        return None, None
    completed = subprocess.run(
        [executable, "--version"],
        check=False,
        capture_output=True,
        text=True,
    )
    output = "\n".join(
        part.strip() for part in (completed.stdout, completed.stderr) if part.strip()
    )
    return str(Path(executable).resolve()), output


def import_ncu_report() -> Any:
    """从当前 NCU 安装中载入官方 ncu_report module。"""

    try:
        import ncu_report  # type: ignore[import-not-found]

        return ncu_report
    except ImportError:
        executable = shutil.which("ncu")
        if executable is None:
            raise RuntimeError("找不到 ncu，也无法 import ncu_report") from None
        candidate = Path(executable).resolve().parent / "extras" / "python"
        if not (candidate / "ncu_report.py").is_file():
            raise RuntimeError(f"当前 NCU 安装不含 Python Report Interface: {candidate}")
        sys.path.insert(0, str(candidate))
        import ncu_report  # type: ignore[import-not-found]

        return ncu_report


def metric_instance_map(metric: Any) -> dict[int, Any]:
    correlations = metric.correlation_ids()
    if correlations is None or correlations.num_instances() != metric.num_instances():
        raise RuntimeError(f"metric {metric.name()} 的 PC correlation 不完整")
    return {
        int(correlations.value(index)): metric.value(index)
        for index in range(metric.num_instances())
    }


def instruction_opcode(instruction: str) -> str:
    text = instruction.strip()
    text = re.sub(r"^/\*.*?\*/\s*", "", text)
    while text.startswith("@"):
        pieces = text.split(maxsplit=1)
        text = pieces[1] if len(pieces) == 2 else ""
    match = re.match(r"([A-Za-z][A-Za-z0-9_.]*)", text)
    return match.group(1).upper() if match else ""


def producer_category(opcode: str) -> str:
    base = opcode.split(".", 1)[0]
    return base if base in PRODUCER_CATEGORIES[:-1] else "Other"


def source_for_pc(action: Any, pc: int) -> tuple[str, int | None]:
    info = action.source_info(pc)
    if info is None:
        return "", None
    return info.file_name(), int(info.line())


def write_csv(path: Path, fieldnames: Iterable[str], rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(fieldnames),
            extrasaction="ignore",
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)


def audit_one(label: str, report_path: Path, ncu_report: Any) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    context = ncu_report.load_report(report_path)
    if context.num_ranges() != 1:
        raise RuntimeError(f"{report_path}: 预期 1 个 range，实际 {context.num_ranges()}")
    report_range = context.range_by_idx(0)
    if report_range.num_actions() != 1:
        raise RuntimeError(
            f"{report_path}: 预期 1 个 action，实际 {report_range.num_actions()}"
        )
    action = report_range.action_by_idx(0)
    names = tuple(action.metric_names())
    missing = [name for name in (CONSUMER_ALL, CONSUMER_NOT_ISSUED) if name not in names]
    if missing:
        raise RuntimeError(f"{report_path}: 缺少 consumer metric: {missing}")

    metric_inventory: list[dict[str, Any]] = []
    for name in names:
        metric = action.metric_by_name(name)
        metric_inventory.append(
            {
                "report": label,
                "metric_name": name,
                "value": metric.value(),
                "unit": metric.unit(),
                "num_instances": metric.num_instances(),
                "has_correlation_ids": metric.has_correlation_ids(),
            }
        )

    all_metric = action.metric_by_name(CONSUMER_ALL)
    not_issued_metric = action.metric_by_name(CONSUMER_NOT_ISSUED)
    all_by_pc = metric_instance_map(all_metric)
    not_issued_by_pc = metric_instance_map(not_issued_metric)
    if set(all_by_pc) != set(not_issued_by_pc):
        raise RuntimeError(f"{report_path}: All / Not-issued PC 集合不一致")

    rows: list[dict[str, Any]] = []
    for pc in sorted(all_by_pc):
        all_value = all_by_pc[pc]
        not_issued_value = not_issued_by_pc[pc]
        if all_value == 0 and not_issued_value == 0:
            continue
        instruction = action.sass_by_pc(pc)
        source_file, source_line = source_for_pc(action, pc)
        rows.append(
            {
                "sass_address_pc": f"0x{pc:x}",
                "sass_instruction": instruction.strip(),
                "opcode": instruction_opcode(instruction),
                "source_file": source_file,
                "source_line": "" if source_line is None else source_line,
                "warp_stall_sampling_short_scoreboard_all": all_value,
                "warp_stall_sampling_short_scoreboard_not_issued": not_issued_value,
            }
        )

    attributed_candidates = [
        name
        for name in names
        if "attribut" in name.casefold() and "stall" in name.casefold()
    ]
    summary = {
        "report": label,
        "path": str(report_path),
        "sha256": sha256(report_path),
        "kernel": action.name(),
        "metric_count": len(names),
        "producer_attribution_metric_candidates": attributed_candidates,
        "producer_attribution_extracted": False,
        "consumer": {
            "all": {
                "metric_name": CONSUMER_ALL,
                "unit": all_metric.unit(),
                "total": all_metric.value(),
                "instance_sum": sum(all_by_pc.values()),
                "nonzero_instances": sum(value != 0 for value in all_by_pc.values()),
            },
            "not_issued": {
                "metric_name": CONSUMER_NOT_ISSUED,
                "unit": not_issued_metric.unit(),
                "total": not_issued_metric.value(),
                "instance_sum": sum(not_issued_by_pc.values()),
                "nonzero_instances": sum(
                    value != 0 for value in not_issued_by_pc.values()
                ),
            },
            "nonzero_union_rows": len(rows),
        },
    }
    return summary, rows, metric_inventory


def command_audit(args: argparse.Namespace) -> int:
    ncu_report = import_ncu_report()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    reports = (("high", args.high.resolve()), ("k_only", args.k_only.resolve()))
    summaries: list[dict[str, Any]] = []
    inventory: list[dict[str, Any]] = []
    consumer_fields = (
        "sass_address_pc",
        "sass_instruction",
        "opcode",
        "source_file",
        "source_line",
        "warp_stall_sampling_short_scoreboard_all",
        "warp_stall_sampling_short_scoreboard_not_issued",
    )
    for label, report in reports:
        if not report.is_file():
            raise FileNotFoundError(report)
        summary, rows, metrics = audit_one(label, report, ncu_report)
        summaries.append(summary)
        inventory.extend(metrics)
        write_csv(
            output_dir / f"{label}_consumer_short_scoreboard_by_pc.csv",
            consumer_fields,
            rows,
        )

    ncu_path, version = ncu_version()
    audit = {
        "schema_version": 1,
        "scope": "offline report interface audit; no kernel launch or profiling",
        "ncu_executable": ncu_path,
        "ncu_version": version,
        "python_report_interface_module": str(Path(ncu_report.__file__).resolve()),
        "producer_attribution_extracted": False,
        "producer_attribution_blocker": (
            "Loaded actions expose no metric whose name identifies Attributed Stalls; "
            "consumer Warp Stall Sampling data is exported separately and is not substituted."
        ),
        "reports": summaries,
    }
    (output_dir / "report_interface_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    write_csv(
        output_dir / "report_metric_inventory.csv",
        (
            "report",
            "metric_name",
            "value",
            "unit",
            "num_instances",
            "has_correlation_ids",
        ),
        inventory,
    )
    print(json.dumps(audit, ensure_ascii=False, indent=2))
    return 0


def normalized_header(value: str) -> str:
    return re.sub(r"\s+", " ", value.replace("—", "-").replace("–", "-").strip()).casefold()


def read_source_page_csv(
    path: Path, attributed_column: str | None
) -> tuple[list[dict[str, str]], str, str, str, str | None]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        raw_rows = list(csv.reader(handle))
    header_index = None
    for index, row in enumerate(raw_rows):
        normalized = [normalized_header(cell) for cell in row]
        if "address" in normalized and any("source" == cell for cell in normalized):
            header_index = index
            break
    if header_index is None:
        raise ValueError(f"{path}: 找不到 Source -> SASS CSV 的 Address/Source 表头")
    header = raw_rows[header_index]
    normalized = [normalized_header(cell) for cell in header]

    if attributed_column is not None:
        target = normalized_header(attributed_column)
        matches = [index for index, value in enumerate(normalized) if value == target]
    else:
        matches = [
            index
            for index, value in enumerate(normalized)
            if "attributed stalls" in value
            and "short" in value
            and "scoreboard" in value
        ]
    if len(matches) != 1:
        candidates = [cell for cell in header if "attributed" in normalized_header(cell)]
        raise ValueError(
            f"{path}: 无法唯一确定 Attributed Stalls — Short Scoreboard 列；"
            f"候选={candidates!r}。必要时用 --*-attributed-column 给出完整表头。"
        )
    attributed_name = header[matches[0]]

    consumer_candidates = [
        index
        for index, value in enumerate(normalized)
        if "short" in value
        and "scoreboard" in value
        and "not" in value
        and "issued" in value
        and "attributed" not in value
    ]
    consumer_name = header[consumer_candidates[0]] if len(consumer_candidates) == 1 else None
    address_name = header[normalized.index("address")]
    source_name = header[normalized.index("source")]
    rows: list[dict[str, str]] = []
    for raw in raw_rows[header_index + 1 :]:
        if not raw or len(raw) < len(header):
            continue
        row = dict(zip(header, raw, strict=False))
        if row.get(address_name, "").strip():
            rows.append(row)
    return rows, attributed_name, address_name, source_name, consumer_name


def decimal_value(value: str, *, field: str, path: Path) -> Decimal:
    text = value.strip().replace(",", "")
    if text in ("", "-", "n/a"):
        return Decimal(0)
    try:
        return Decimal(text)
    except InvalidOperation as error:
        raise ValueError(f"{path}: {field} 含非数值 {value!r}") from error


def decimal_text(value: Decimal) -> str:
    return format(value, "f")


def parse_pc(value: str) -> int:
    return int(value.strip(), 0)


def report_enrichment(report: Path | None) -> dict[int, dict[str, Any]]:
    if report is None:
        return {}
    ncu_report = import_ncu_report()
    context = ncu_report.load_report(report.resolve())
    action = context.range_by_idx(0).action_by_idx(0)
    all_by_pc = metric_instance_map(action.metric_by_name(CONSUMER_ALL))
    not_issued_by_pc = metric_instance_map(action.metric_by_name(CONSUMER_NOT_ISSUED))
    enrichment: dict[int, dict[str, Any]] = {}
    for pc in all_by_pc:
        source_file, source_line = source_for_pc(action, pc)
        enrichment[pc] = {
            "source_file": source_file,
            "source_line": "" if source_line is None else source_line,
            "warp_stall_sampling_short_scoreboard_all": all_by_pc[pc],
            "warp_stall_sampling_short_scoreboard_not_issued": not_issued_by_pc[pc],
        }
    return enrichment


def normalize_producer_rows(
    label: str,
    gui_csv: Path,
    attributed_column: str | None,
    report: Path | None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    (
        raw_rows,
        attributed_name,
        address_name,
        source_name,
        gui_consumer_name,
    ) = read_source_page_csv(gui_csv, attributed_column)
    enrichment = report_enrichment(report)
    normalized_rows: list[dict[str, Any]] = []
    for row in raw_rows:
        attributed = decimal_value(row[attributed_name], field=attributed_name, path=gui_csv)
        if attributed == 0:
            continue
        pc = parse_pc(row[address_name])
        instruction = row[source_name].strip()
        opcode = instruction_opcode(instruction)
        extra = enrichment.get(pc, {})
        normalized_rows.append(
            {
                "report": label,
                "sass_address_pc": f"0x{pc:x}",
                "sass_instruction": instruction,
                "opcode": opcode,
                "producer_category": producer_category(opcode),
                "attributed_stalls_short_scoreboard": decimal_text(attributed),
                "source_file": extra.get("source_file", ""),
                "source_line": extra.get("source_line", ""),
                "warp_stall_sampling_short_scoreboard_all": extra.get(
                    "warp_stall_sampling_short_scoreboard_all", ""
                ),
                "warp_stall_sampling_short_scoreboard_not_issued": extra.get(
                    "warp_stall_sampling_short_scoreboard_not_issued",
                    row.get(gui_consumer_name, "") if gui_consumer_name else "",
                ),
            }
        )
    metadata = {
        "gui_csv": str(gui_csv.resolve()),
        "gui_csv_sha256": sha256(gui_csv),
        "attributed_column": attributed_name,
        "raw_sass_rows": len(raw_rows),
        "nonzero_attributed_rows": len(normalized_rows),
    }
    if report is not None:
        metadata.update(
            {
                "report": str(report.resolve()),
                "report_sha256": sha256(report),
                "consumer_short_scoreboard_all_total": decimal_text(
                    sum(
                        (
                            Decimal(
                                str(
                                    item[
                                        "warp_stall_sampling_short_scoreboard_all"
                                    ]
                                )
                            )
                            for item in enrichment.values()
                        ),
                        Decimal(0),
                    )
                ),
                "consumer_short_scoreboard_not_issued_total": decimal_text(
                    sum(
                        (
                            Decimal(
                                str(
                                    item[
                                        "warp_stall_sampling_short_scoreboard_not_issued"
                                    ]
                                )
                            )
                            for item in enrichment.values()
                        ),
                        Decimal(0),
                    )
                ),
            }
        )
    return normalized_rows, metadata


def ratio_text(numerator: Decimal, denominator: Decimal) -> str:
    if denominator == 0:
        return "" if numerator == 0 else "inf"
    return decimal_text(numerator / denominator)


def command_aggregate(args: argparse.Namespace) -> int:
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    inputs = (
        (
            "high",
            args.high_gui_csv.resolve(),
            args.high_attributed_column,
            args.high_report.resolve() if args.high_report else None,
        ),
        (
            "k_only",
            args.k_only_gui_csv.resolve(),
            args.k_only_attributed_column,
            args.k_only_report.resolve() if args.k_only_report else None,
        ),
    )
    rows_by_label: dict[str, list[dict[str, Any]]] = {}
    metadata: dict[str, Any] = {}
    producer_fields = (
        "report",
        "sass_address_pc",
        "sass_instruction",
        "opcode",
        "producer_category",
        "attributed_stalls_short_scoreboard",
        "source_file",
        "source_line",
        "warp_stall_sampling_short_scoreboard_all",
        "warp_stall_sampling_short_scoreboard_not_issued",
    )
    for label, gui_csv, column, report in inputs:
        rows, input_metadata = normalize_producer_rows(
            label, gui_csv, column, report
        )
        rows_by_label[label] = rows
        metadata[label] = input_metadata
        write_csv(
            output_dir / f"{label}_producer_attribution_by_pc.csv",
            producer_fields,
            rows,
        )
        top_rows = sorted(
            rows,
            key=lambda row: (
                -Decimal(row["attributed_stalls_short_scoreboard"]),
                parse_pc(row["sass_address_pc"]),
            ),
        )[:20]
        write_csv(
            output_dir / f"{label}_producer_attribution_top20.csv",
            producer_fields,
            top_rows,
        )

    totals: dict[str, Decimal] = {}
    categories: dict[str, dict[str, Decimal]] = {}
    other_opcodes: dict[str, dict[str, Decimal]] = {}
    for label, rows in rows_by_label.items():
        totals[label] = sum(
            (Decimal(row["attributed_stalls_short_scoreboard"]) for row in rows),
            Decimal(0),
        )
        category_values = defaultdict(Decimal)
        other_values = defaultdict(Decimal)
        for row in rows:
            value = Decimal(row["attributed_stalls_short_scoreboard"])
            category_values[row["producer_category"]] += value
            if row["producer_category"] == "Other":
                other_values[row["opcode"] or "<unknown>"] += value
        categories[label] = dict(category_values)
        other_opcodes[label] = dict(other_values)

    comparison: list[dict[str, str]] = []
    for category in PRODUCER_CATEGORIES:
        high = categories["high"].get(category, Decimal(0))
        k_only = categories["k_only"].get(category, Decimal(0))
        delta = high - k_only
        comparison.append(
            {
                "producer_opcode": category,
                "high": decimal_text(high),
                "k_only": decimal_text(k_only),
                "absolute_delta_high_minus_k_only": decimal_text(delta),
                "relative_delta_vs_k_only": ratio_text(delta, k_only),
                "high_share": ratio_text(high, totals["high"]),
                "k_only_share": ratio_text(k_only, totals["k_only"]),
            }
        )
    comparison_fields = (
        "producer_opcode",
        "high",
        "k_only",
        "absolute_delta_high_minus_k_only",
        "relative_delta_vs_k_only",
        "high_share",
        "k_only_share",
    )
    write_csv(
        output_dir / "producer_opcode_comparison.csv",
        comparison_fields,
        comparison,
    )

    other_comparison: list[dict[str, str]] = []
    for opcode in sorted(set(other_opcodes["high"]) | set(other_opcodes["k_only"])):
        high = other_opcodes["high"].get(opcode, Decimal(0))
        k_only = other_opcodes["k_only"].get(opcode, Decimal(0))
        other_comparison.append(
            {
                "opcode": opcode,
                "high": decimal_text(high),
                "k_only": decimal_text(k_only),
                "absolute_delta_high_minus_k_only": decimal_text(high - k_only),
            }
        )
    write_csv(
        output_dir / "producer_other_opcode_detail.csv",
        ("opcode", "high", "k_only", "absolute_delta_high_minus_k_only"),
        other_comparison,
    )

    checks: dict[str, Any] = {
        "schema_version": 1,
        "metric": "Attributed Stalls — Short Scoreboard",
        "statistic": "absolute warp stall sample attribution to producer SASS PC",
        "inputs": metadata,
        "reports": {},
    }
    for label in ("high", "k_only"):
        category_sum = sum(categories[label].values(), Decimal(0))
        consumer_not_issued_text = metadata[label].get(
            "consumer_short_scoreboard_not_issued_total"
        )
        consumer_not_issued = (
            Decimal(consumer_not_issued_text)
            if consumer_not_issued_text is not None
            else None
        )
        checks["reports"][label] = {
            "nonzero_producer_rows": len(rows_by_label[label]),
            "producer_row_total": decimal_text(totals[label]),
            "producer_category_total": decimal_text(category_sum),
            "aggregation_balances": category_sum == totals[label],
            "consumer_not_issued_total": (
                decimal_text(consumer_not_issued)
                if consumer_not_issued is not None
                else None
            ),
            "consumer_not_issued_minus_producer_attribution": (
                decimal_text(consumer_not_issued - totals[label])
                if consumer_not_issued is not None
                else None
            ),
            "note": (
                "Consumer and producer totals are different statistics and need not match; "
                "the signed difference is reported without assuming it is an error."
            ),
        }
    (output_dir / "producer_attribution_integrity.json").write_text(
        json.dumps(checks, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(checks, ensure_ascii=False, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    audit = subparsers.add_parser("audit", help="审计两个原始 report 的公开 metric/consumer 数据")
    audit.add_argument("--high", type=Path, required=True)
    audit.add_argument("--k-only", type=Path, required=True)
    audit.add_argument("--output-dir", type=Path, required=True)
    audit.set_defaults(func=command_audit)

    aggregate = subparsers.add_parser(
        "aggregate", help="从 NCU GUI Source -> SASS CSV 聚合真实 producer attribution"
    )
    aggregate.add_argument("--high-gui-csv", type=Path, required=True)
    aggregate.add_argument("--k-only-gui-csv", type=Path, required=True)
    aggregate.add_argument("--high-report", type=Path)
    aggregate.add_argument("--k-only-report", type=Path)
    aggregate.add_argument("--high-attributed-column")
    aggregate.add_argument("--k-only-attributed-column")
    aggregate.add_argument("--output-dir", type=Path, required=True)
    aggregate.set_defaults(func=command_aggregate)
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
