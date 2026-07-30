from __future__ import annotations

import torch

from learning_debug.tensor_probe import probe


# This file is a disposable workbench.  It deliberately does not import or
# modify src/msa_lab/contracts/support.py.  Copy only the line(s) currently
# under investigation into the ACTIVE WORKBENCH section, inspect them here,
# then make the understood patch in support.py yourself.

B = 1
N = 4
Hkv = 1
Ksel = 2
seq_len = N
block_size = 2

# Every row is valid under the raw Phase-1 contract.  Keeping this tiny and free
# of padding lets the first experiments focus on shape and broadcasting.
block_ids = torch.tensor(
    [
        [
            [[0, 1]],
            [[0, 1]],
            [[1, 0]],
            [[1, 0]],
        ]
    ],
    dtype=torch.int64,
)

probe("00 input block_ids", block_ids, expected_shape=(B, N, Hkv, Ksel))


# ---------------------------------------------------------------------------
# ACTIVE WORKBENCH
# ---------------------------------------------------------------------------
# Start with only one line from your current attempt.  Run under the debugger,
# step over that line, and inspect the following probe.  Add the next line only
# after the current shape and values make sense.

# Current first step from support.py: block ID -> block-start token ID.
token_ids = block_ids * block_size
probe("01 block starts", token_ids, expected_shape=(B, N, Hkv, Ksel))

# Paste or write the next line you want to investigate below this marker.
# Keep the probe immediately after it and state the shape you expect.
#
# Example workflow (do not uncomment all steps at once):
#
# token_ids = <your next attempted expression>
# probe(
#     "02 after the attempted expression",
#     token_ids,
#     expected_shape=(B, N, Hkv, Ksel, block_size),
# )
#
# token_ids = <your flatten attempt>
# probe(
#     "03 candidate token IDs",
#     token_ids,
#     expected_shape=(B, N, Hkv, Ksel * block_size),
# )
#
# query_idx = <your query-index attempt>
# probe("04 query index", query_idx, expected_shape=(1, N, 1, 1))
#
# visible = <your causal-comparison attempt>
# probe(
#     "05 visible in candidate space",
#     visible,
#     expected_shape=(B, N, Hkv, Ksel * block_size),
# )

print("\nWorkbench reached the active stopping point.")
print("Add exactly one next Tensor line, keep a probe after it, then run again.")
