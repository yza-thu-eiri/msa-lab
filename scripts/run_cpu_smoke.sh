#!/usr/bin/env bash
set -euo pipefail

python -m pip install -e '.[dev]'
pytest
python -m msa_lab.training.cli --config configs/dense_smoke.json
