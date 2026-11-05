# P3-C02 S05 · 第一轮编译与资源证据

本目录只准备 S05 的第一轮 4-Warp baseline 编译观测，不执行性能计时，也不修改 S04 learner-owned Kernel。

固定 specialization：

```text
Q[32,64] FP16
K[70,64] FP16
V[70,32] FP16
O[32,32] FP16
LSE[32] FP32
BLOCK_QO_ROWS=16
BLOCK_KV_ROWS=32
BLOCK_QK_COLS=64
BLOCK_VO_COLS=32
num_warps=4
grid=(2,)
```

由 learner 执行：

```bash
bash runs/p3_c02_s05_compile_evidence/run_compile_evidence.sh
```

脚本使用 Triton `warmup` 编译固定 specialization，并加载 cubin 读取 driver 资源属性；**不会 Launch Kernel，也不会产生 GPU timing**。每次运行创建新的时间戳目录，不覆盖历史。

预期保存：

```text
command.txt                 实际 Python 命令和编译环境变量
nvidia_smi.log             执行时 GPU/driver 原始环境
nvidia_smi_exit_code.txt
stdout_stderr.log           完整编译输出，包含强制重编译时的 ptxas -v 日志
exit_code.txt
artifacts/environment.json
artifacts/compile_metadata.json
artifacts/cache_manifest.json
artifacts/resources.json
artifacts/artifact_manifest.json
artifacts/dense_fa2_forward.source
artifacts/dense_fa2_forward.ttir
artifacts/dense_fa2_forward.ttgir
artifacts/dense_fa2_forward.llir
artifacts/dense_fa2_forward.ptx
artifacts/dense_fa2_forward.cubin
artifacts/dense_fa2_forward.sass    若 bundled cuobjdump 成功
artifacts/sass_error.log            若 SASS 反汇编不可用
```

证据边界：TTGIR 回答 Triton GPU 布局与 reduction/dot lowering；PTX 回答虚拟 NVIDIA ISA 层的指令和寄存器声明；cubin/SASS 才对应实际 SM86 机器代码。`resources.json` 的 `driver_local_size_words_per_thread_as_n_spills` 来自 Triton 3.6.0 的 `n_spills` 字段，但其底层来源是 `LOCAL_SIZE_BYTES / 4`，不能单独当作 spill 指令次数。是否有 spill load/store，优先检查同次编译的 ptxas 原始日志和实际 SASS。

第一轮完成后停止。4/8-Warp 性能实验将在 learner 先阅读这些原始产物后单独准备。
