#!/usr/bin/env bash
set -euo pipefail

CONFIG="${1:-configs/a4000_dense_smoke.json}"
python -m msa_lab.training.cli --config "${CONFIG}"
