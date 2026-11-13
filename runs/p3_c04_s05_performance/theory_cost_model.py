"""P3-C04 S05: reproducible *arithmetic work model* for all 6 Stage B cases.

CPU + Python stdlib only. Reads committed run manifests and all-60 medians;
does NOT initialize CUDA or modify recorded experiments.

From repo root:
  python runs/p3_c04_s05_performance/theory_cost_model.py
  python runs/p3_c04_s05_performance/theory_cost_model.py --format csv

Read S05_THEORETICAL_WORK_AND_HEADROOM.md before interpreting columns:
These are dot-equivalent FLOPs and approximation counts, NOT executed
instruction counts, DRAM byte counts, or attainable wall-clock speedups.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path


RUNS_ROOT = Path(__file__).resolve().parent
# The N4096/K8 per-object evidence is split between two reviewed runs;
# intentionally do NOT rerun those already validated objects.
RUNS: dict[tuple[int, int], dict[str, str]] = {
    (1024, 8): {"default": "stage_a_20261113_222720_isolated_EOSO5r"},
    (1024, 32): {"default": "stage_a_20261113_225207_isolated_VxSQhB"},
    (4096, 8): {
        "default": "stage_a_20261113_220228_isolated_9yzrZM",
        "index": "stage_a_20261113_223740_isolated_rfcHWj",
        "selection": "stage_a_20261113_223740_isolated_rfcHWj",
    },
    (4096, 32): {"default": "stage_a_20261113_230137_isolated_hTyJQb"},
    (8192, 8): {"default": "stage_a_20261113_231843_isolated_zsMGin"},
    (8192, 32): {"default": "stage_a_20261113_233716_isolated_2PWfcN"},
}
OBJECTS = ("index", "selection", "main", "joint", "dense")

# Source-level tile contract at the reviewed commit:
# Index: BLOCK_M=16, BLOCK_D=32, BLOCK_K=64; both causal and future tiles
# execute tl.dot before score masking.
# Main: CTA=(b,q,hkv), tl.dot matrices [BLOCK_M=16,BLOCK_N=16,D=64]
#       twice per selected block; actual G=Hq/Hkv=8 valid rows.
INDEX_BLOCK_M = 16
INDEX_BLOCK_K = 64
MAIN_BLOCK_M = 16
MAIN_BLOCK_N = 16


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def evidence_file(n: int, k: int, obj: str, filename: str) -> Path:
    choices = RUNS[(n, k)]
    run = choices.get(obj, choices["default"])
    return RUNS_ROOT / run / "results" / obj / filename


def case_row(n: int, k: int) -> dict[str, int | float]:
    manifests = {
        obj: read_json(evidence_file(n, k, obj, "manifest.json"))
        for obj in OBJECTS
    }
    for obj, meta in manifests.items():
        c = meta["case"]
        if (c["sequence_length"], c["k_sel"]) != (n, k):
            raise AssertionError(f"{n}/{k}/{obj}: recorded geometry mismatch")
        if meta["status"] != "EXECUTION_PASS_PERFORMANCE_UNREVIEWED":
            raise AssertionError(f"{n}/{k}/{obj}: not a completed timing run")
        if meta["graph"]["node_count"] != (3 if obj == "joint" else 1):
            raise AssertionError(f"{n}/{k}/{obj}: unexpected graph node count")

    c = manifests["joint"]["case"]
    B, Hq, Hkv = c["batch_size"], c["num_query_heads"], c["num_kv_heads"]
    D, Di = c["head_dim"], c["index_dim"]
    bs, block_k = c["block_size"], c["block_k"]
    if (B, Hq, Hkv, D, Di, bs, block_k) != (1, 32, 4, 64, 32, 16, 64):
        raise AssertionError(f"{n}/{k}: expected reviewed six-case geometry")
    if n % bs or n % INDEX_BLOCK_M or n % block_k or MAIN_BLOCK_N != bs:
        raise AssertionError(f"{n}/{k}: non-tiled geometry needs a different model")
    if Hq % Hkv or Hq // Hkv > MAIN_BLOCK_M or k > n // bs:
        raise AssertionError(f"{n}/{k}: invalid group/selection width")

    nb = n // bs
    G = Hq // Hkv
    causal_per_head = n * (n + 1) // 2
    # For each 16-query local block j (0-indexed) valid_count=min(K,j+1).
    # sum_{j=0..nb-1} min(k,j+1) = k*nb - k*(k-1)/2.
    selected_blocks_per_16_queries = k * nb - k * (k - 1) // 2
    main_selected_loops = B * Hkv * bs * selected_blocks_per_16_queries
    # Per 16-query block: 16*16*k_j nominal eligible Token-pairs,
    # minus 120 masked future tokens in the mandatory local block.
    # All earlier selected blocks are fully visible.
    selected_pairs_expected = (
        B * Hkv
        * (bs * bs * selected_blocks_per_16_queries
           - (bs * (bs - 1) // 2) * nb)
    )
    causal_pairs_expected = B * Hkv * causal_per_head
    actual = read_json(evidence_file(n, k, "joint", "correctness.json"))["effective_support"]
    selected_pairs = int(actual["effective_support_tokens_sum"])
    causal_pairs = int(actual["causal_denominator_tokens_sum"])
    if (selected_pairs, causal_pairs) != (selected_pairs_expected, causal_pairs_expected):
        raise AssertionError(
            f"{n}/{k}: metadata support ({selected_pairs},{causal_pairs}) "
            f"!= independent combinatorial model "
            f"({selected_pairs_expected},{causal_pairs_expected})"
        )
    density = selected_pairs / causal_pairs
    if abs(density - float(actual["effective_support_density"])) > 1e-7:
        raise AssertionError(f"{n}/{k}: support density mismatch")

    # Count multiply/add as 2 FLOPs per FMA; only QK/PV matmuls,
    # no softmax/scale/reductions/metadata operations in these columns.
    dense_flops = 4 * B * Hq * D * causal_per_head
    index_full_dot_flops = 2 * B * Hkv * Di * n * n
    index_causal_ideal_flops = 2 * B * Hkv * Di * causal_per_head
    main_useful_dot_flops = 4 * G * D * selected_pairs
    main_tile_dot_flops = (
        4 * MAIN_BLOCK_M * MAIN_BLOCK_N * D * main_selected_loops
    )
    joint_nominal_dot_flops = index_full_dot_flops + main_tile_dot_flops
    joint_useful_dot_flops = index_full_dot_flops + main_useful_dot_flops

    # Non-FLOP reduction-work proxy, NOT a literal GPU instruction count.
    # Each heavy Selection [16,Nb] program performs k tl.argmax passes.
    # A reduction over Nb values requires roughly Nb-1 pairwise comparisons
    # per query-row, ignoring tie handling, score updates and canonical sort.
    selection_heavy_ctas = B * Hkv * (nb - k)
    selection_argmax_pairwise_proxy = (
        selection_heavy_ctas * bs * k * (nb - 1)
    )
    medians: dict[str, float] = {}
    for obj in OBJECTS:
        summary = read_json(evidence_file(n, k, obj, "summary.json"))
        if summary["sample_count"] != 60:
            raise AssertionError(f"{n}/{k}/{obj}: incomplete samples")
        medians[obj] = float(summary["median_amortized_gpu_us"])

    return {
        "N": n, "Ksel": k, "Nb": nb,
        "effective_pairs_per_Hkv_group_sum": selected_pairs,
        "causal_pairs_per_Hkv_group_sum": causal_pairs,
        "density": density,
        "index_ctas": B * Hkv * (n // INDEX_BLOCK_M) * (n // INDEX_BLOCK_K),
        "selection_heavy_ctas": selection_heavy_ctas,
        "selection_argmax_pairwise_proxy": selection_argmax_pairwise_proxy,
        "main_ctas": B * Hkv * n,
        "main_selected_block_loops": main_selected_loops,
        "dense_causal_dot_GF": dense_flops / 1e9,
        "index_full_square_dot_GF": index_full_dot_flops / 1e9,
        "index_causal_ideal_dot_GF": index_causal_ideal_flops / 1e9,
        "main_useful_dot_GF": main_useful_dot_flops / 1e9,
        "main_tiled_dot_GF": main_tile_dot_flops / 1e9,
        "joint_useful_dot_GF": joint_useful_dot_flops / 1e9,
        "joint_nominal_dot_GF": joint_nominal_dot_flops / 1e9,
        "main_tile_over_useful": main_tile_dot_flops / main_useful_dot_flops,
        "ideal_main_useful_speedup": dense_flops / main_useful_dot_flops,
        "ideal_joint_useful_dot_ratio": dense_flops / joint_useful_dot_flops,
        "ideal_joint_nominal_dot_ratio": dense_flops / joint_nominal_dot_flops,
        "measured_index_us": medians["index"],
        "measured_selection_us": medians["selection"],
        "measured_main_us": medians["main"],
        "measured_joint_us": medians["joint"],
        "measured_dense_us": medians["dense"],
        "measured_main_speedup": medians["dense"] / medians["main"],
        "measured_joint_speedup": medians["dense"] / medians["joint"],
        "joint_over_dense_time": medians["joint"] / medians["dense"],
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--format", choices=("csv", "markdown"), default="markdown")
    args = p.parse_args()
    rows = [case_row(n, k) for n, k in sorted(RUNS)]
    if args.format == "csv":
        writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    else:
        print("N | K | density | Dense GF | Index GF | Main useful GF | Main tiled GF"
              " | Joint nominal GF | ideal useful Main | nominal Joint dot ratio"
              " | measured Joint speedup")
        print("---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:")
        for r in rows:
            print(
                f"{r['N']} | {r['Ksel']} | {r['density']:.4%}"
                f" | {r['dense_causal_dot_GF']:.3f}"
                f" | {r['index_full_square_dot_GF']:.3f}"
                f" | {r['main_useful_dot_GF']:.3f}"
                f" | {r['main_tiled_dot_GF']:.3f}"
                f" | {r['joint_nominal_dot_GF']:.3f}"
                f" | {r['ideal_main_useful_speedup']:.2f}x"
                f" | {r['ideal_joint_nominal_dot_ratio']:.2f}x"
                f" | {r['measured_joint_speedup']:.3f}x"
            )


if __name__ == "__main__":
    main()
