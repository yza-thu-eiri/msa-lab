# Seed v1.0 validation

## CPU baseline

Creation and validation environment:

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

## Dense project closure

```text
configs/dense_overfit.json
100 steps
eval_accuracy = 1.0
eval_loss < 1e-4
```

## A4000 adoption validation

Environment:

- Python 3.12.13
- PyTorch 2.11.0+cu128
- CUDA runtime 12.8
- Triton 3.6.0
- NVIDIA RTX A4000

Passed:

- CUDA FP32 training;
- CUDA FP16 training with GradScaler;
- CUDA BF16 training;
- exact checkpoint/resume smoke;
- eval checkpoint loading;
- autoregressive generation.

## Covered

- configuration and GQA validation;
- dense GQA O/LSE vs independent manual Reference;
- model forward/backward and per-layer aux;
- train/eval/generate;
- metrics extras and run manifest;
- checkpoint/resume step and token continuity;
- resume incompatibility rejection;
- dense overfit closure;
- A4000 smoke validation.

## Remaining learning surfaces

- all MSA algorithm components;
- Triton MSA kernels;
- distributed training;
- sparse routing and support selection;
- manual sparse backward.
