# Seed v0.2 validation

Creation environment:

- Python 3.13.5;
- PyTorch 2.10.0 CPU;
- Linux x86_64.

Validation:

```text
pytest -q
10 tests passed

python -m compileall -q src
passed
```

Dense project closure:

```text
configs/dense_overfit.json
100 steps
eval_accuracy = 1.0
eval_loss < 1e-4
```

Covered:

- configuration and GQA validation;
- dense GQA O/LSE vs independent manual Reference;
- model forward/backward and per-layer aux;
- train/eval/generate;
- metrics extras and run manifest;
- checkpoint/resume step and token continuity;
- resume incompatibility rejection;
- dense overfit closure.

Still pending:

- A4000/CUDA smoke;
- CUDA FP16/BF16;
- Triton;
- all MSA learning surfaces;
- exact restart trajectory on GPU;
- distributed training.
