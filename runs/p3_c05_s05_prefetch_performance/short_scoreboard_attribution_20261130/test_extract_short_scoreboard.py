#!/usr/bin/env python3
"""``extract_short_scoreboard.py`` 的纯离线最窄测试。"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import tempfile
import unittest
from pathlib import Path


SCRIPT = Path(__file__).with_name("extract_short_scoreboard.py")
SPEC = importlib.util.spec_from_file_location("extract_short_scoreboard", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def write_gui_csv(path: Path, values: tuple[tuple[str, str, str], ...]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("Kernel Name", "synthetic_offline_test"))
        writer.writerow(
            (
                "Address",
                "Source",
                "Attributed Stalls — Short Scoreboard",
            )
        )
        writer.writerows(values)


class ExtractionTests(unittest.TestCase):
    def test_opcode_classification_does_not_fold_ldgsts_into_ldg(self) -> None:
        self.assertEqual(MODULE.instruction_opcode("@P0 LDS.U.128 R8, [R2]"), "LDS.U.128")
        self.assertEqual(MODULE.producer_category("LDS.U.128"), "LDS")
        self.assertEqual(MODULE.producer_category("LDGSTS.E.BYPASS.128"), "Other")

    def test_aggregate_preserves_nonzero_rows_and_balances_categories(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            high = root / "high.csv"
            k_only = root / "k_only.csv"
            output = root / "out"
            write_gui_csv(
                high,
                (
                    ("0x10", "LDS.U.128 R8, [R2]", "2.50"),
                    ("0x20", "LDGSTS.E.BYPASS.128 [R2], R8", "1.25"),
                    ("0x30", "BAR.SYNC 0", "0"),
                ),
            )
            write_gui_csv(
                k_only,
                (
                    ("0x10", "LDS.U.128 R8, [R2]", "1.00"),
                    ("0x40", "BAR.SYNC 0", "3.00"),
                ),
            )
            args = argparse.Namespace(
                high_gui_csv=high,
                k_only_gui_csv=k_only,
                high_report=None,
                k_only_report=None,
                high_attributed_column=None,
                k_only_attributed_column=None,
                output_dir=output,
            )
            self.assertEqual(MODULE.command_aggregate(args), 0)

            with (output / "high_producer_attribution_by_pc.csv").open(
                encoding="utf-8", newline=""
            ) as handle:
                high_rows = list(csv.DictReader(handle))
            self.assertEqual(len(high_rows), 2)
            self.assertEqual(
                [row["attributed_stalls_short_scoreboard"] for row in high_rows],
                ["2.50", "1.25"],
            )

            with (output / "producer_opcode_comparison.csv").open(
                encoding="utf-8", newline=""
            ) as handle:
                comparison = {
                    row["producer_opcode"]: row for row in csv.DictReader(handle)
                }
            self.assertEqual(comparison["LDS"]["high"], "2.50")
            self.assertEqual(comparison["LDS"]["k_only"], "1.00")
            self.assertEqual(comparison["Other"]["high"], "1.25")
            self.assertEqual(comparison["BAR"]["k_only"], "3.00")


if __name__ == "__main__":
    unittest.main()
