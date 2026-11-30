"""32x32 FP32 transpose teaching probe; Triton 3.6.0 / SM86.
Default: actual GPU correctness and compilation. --offline: compile SM86 only.
"""
import argparse
import json
import re
from pathlib import Path

import triton
from triton.experimental import gluon as g
from triton.experimental.gluon import language as gl


@g.jit
def transpose_a(x_ptr, y_ptr):
    layout_in: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [4, 1], [1, 0])
    r = gl.arange(0, 32, layout=gl.SliceLayout(1, layout_in))
    c = gl.arange(0, 32, layout=gl.SliceLayout(0, layout_in))
    x = gl.load(x_ptr + r[:, None] * 32 + c[None, :])
    gl.store(y_ptr + c[None, :] * 32 + r[:, None], x)


@g.jit
def transpose_b(x_ptr, y_ptr):
    layout_in: gl.constexpr = gl.BlockedLayout([1, 1], [1, 32], [4, 1], [1, 0])
    layout_out: gl.constexpr = gl.BlockedLayout([1, 1], [32, 1], [1, 4], [0, 1])
    r = gl.arange(0, 32, layout=gl.SliceLayout(1, layout_in))
    c = gl.arange(0, 32, layout=gl.SliceLayout(0, layout_in))
    x = gl.load(x_ptr + r[:, None] * 32 + c[None, :])
    x_new = gl.convert_layout(x, layout_out)
    r_out = gl.arange(0, 32, layout=gl.SliceLayout(1, layout_out))
    c_out = gl.arange(0, 32, layout=gl.SliceLayout(0, layout_out))
    gl.store(y_ptr + c_out[None, :] * 32 + r_out[:, None], x_new)


def dump(name, kernel, output, gpu, correctness):
    folder = output / name
    folder.mkdir(parents=True, exist_ok=True)
    for ext in ('ttgir', 'ptx', 'cubin'):
        artifact = kernel.asm[ext]
        path = folder / f'{name}.{ext}'
        if isinstance(artifact, bytes):
            path.write_bytes(artifact)
        else:
            path.write_text(artifact, encoding='utf-8')
    groups = ('ld.global', 'st.global', 'ld.shared', 'st.shared', 'bar.sync', 'shfl.sync')
    lines = {group: [] for group in groups}
    for line in kernel.asm['ptx'].splitlines():
        for group in groups:
            if re.search(r'\b' + re.escape(group) + r'(?:\.|\s)', line):
                lines[group].append(line.strip())
    summary = {
        'triton': triton.__version__, 'mode': 'gpu' if gpu else 'offline',
        'target': str(kernel.metadata.target), 'correctness': correctness,
        'shared_bytes': kernel.metadata.shared,
        'registers_per_thread': kernel.n_regs if gpu else None,
        'spills_reported': kernel.n_spills if gpu else None,
        'static_ptx_instruction_counts': {k: len(v) for k, v in lines.items()},
    }
    (folder / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    (folder / 'selected_ptx.txt').write_text('\n\n'.join(k + '\n' + '\n'.join(v) for k, v in lines.items()), encoding='utf-8')
    print(name, json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--offline', action='store_true', help='Compile SM86 without launching; no correctness or runtime registers.')
    parser.add_argument('--out', type=Path, default=Path('transpose_evidence'))
    args = parser.parse_args()
    if triton.__version__ != '3.6.0':
        raise SystemExit(f'Expected Triton 3.6.0, found {triton.__version__}')
    kernels = [('A', transpose_a), ('B', transpose_b)]
    if args.offline:
        from triton.backends.compiler import GPUTarget
        from triton.experimental.gluon._runtime import GluonASTSource
        for name, fn in kernels:
            src = GluonASTSource(fn, signature={'x_ptr': '*fp32', 'y_ptr': '*fp32'})
            kernel = triton.compile(src, target=GPUTarget('cuda', 86, 32), options={'num_warps': 4})
            dump(name, kernel, args.out, False, None)
    else:
        import torch
        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 6):
            raise SystemExit('Expected a CUDA SM86 device; use --offline for compilation only.')
        x = torch.arange(1024, dtype=torch.float32, device='cuda').reshape(32, 32)
        for name, fn in kernels:
            y = torch.full_like(x, float('nan'))
            kernel = fn[(1,)](x, y, num_warps=4)
            torch.cuda.synchronize()
            ok = torch.equal(y, x.T)
            dump(name, kernel, args.out, True, ok)
            assert ok, f'{name}: transpose mismatch'


if __name__ == '__main__':
    main()
