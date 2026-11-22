#!/usr/bin/env bash
set -euo pipefail

python -m pytest -q tests/
python -m compileall -q src
python -m msa_lab.training.cli --config configs/dense_smoke.json
