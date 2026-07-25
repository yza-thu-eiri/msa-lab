# msa_lab Seed A4000 Adoption

## Environment

- Python: 3.12.13
- PyTorch: 2.11.0+cu128
- CUDA runtime: 12.8
- Triton: 3.6.0
- GPU: NVIDIA RTX A4000
- Compute capability: 8.6

## Validation

- compileall: pass
- pytest: pass
- CPU dense smoke: pass
- CUDA FP32 training: pass
- CUDA FP16 training with GradScaler: pass
- CUDA BF16 training: pass
- exact checkpoint/resume comparison: pass
- eval checkpoint loading: pass
- autoregressive generation: pass

## Adoption outputs

- FP32 final step: 10
- FP32 tokens seen: 640
- FP32 final loss: 32.8489
- FP16 final loss: 32.8456
- BF16 final loss: 32.8613
- Eval loss: 31.5954
- Eval accuracy: 0.0078125
- Generate result: [[0, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2]]

## Defect found during adoption

CUDA checkpoint resume initially failed because CPU RNG and CPU data-generator
states were moved to CUDA by checkpoint map_location.

The fix normalizes these tensors back to CPU uint8 before restoring them.
A CUDA resume regression test was added.

## Boundary

No MSA support, routing, KL, warmup, sparse Reference or Triton MSA kernel has
been implemented yet. Those remain formal course learning surfaces.
