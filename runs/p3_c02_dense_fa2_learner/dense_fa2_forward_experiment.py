"""P3-C02 S04：由 learner 实现并亲自运行的最小 Dense FA2 Forward。"""

import math

import torch
import triton
import triton.language as tl


QK_COLS = 64
VO_COLS = 32

SHAPE_CASES = (
    ("single_tail", 1, 1),
    ("single_full_tile", 16, 32),
    ("double_tail", 17, 33),
    ("baseline", 32, 70),
    ("multi_program_tail", 33, 65),
)

BLOCK_QO_ROWS = 16
BLOCK_QK_COLS = 64
BLOCK_KV_ROWS = 32
BLOCK_VO_COLS = 32
NUM_WARPS = 4
O_RTOL = 2.0e-2
O_ATOL = 2.0e-2
LSE_RTOL = 2.0e-2
LSE_ATOL = 2.0e-2


@triton.jit
def dense_fa2_forward_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    o_ptr,
    lse_ptr,
    qo_rows,
    qk_cols,
    kv_rows,
    vo_cols,
    q_row_stride,
    q_col_stride,
    k_row_stride,
    k_col_stride,
    v_row_stride,
    v_col_stride,
    o_row_stride,
    o_col_stride,
    scale,
    BLOCK_QO_ROWS: tl.constexpr,
    BLOCK_QK_COLS: tl.constexpr,
    BLOCK_KV_ROWS: tl.constexpr,
    BLOCK_VO_COLS: tl.constexpr,
):
    """计算最小 Dense Attention Forward，并额外保存每个 Query 行的 LSE。

    输入：
    - q_ptr：FP16 `Q[qo_rows, qk_cols]` 的设备基础指针。
    - k_ptr：FP16 `K[kv_rows, qk_cols]` 的设备基础指针。
    - v_ptr：FP16 `V[kv_rows, vo_cols]` 的设备基础指针。
    - o_ptr：FP16 `O[qo_rows, vo_cols]` 的设备基础指针。
    - qo_rows：Q/O 共享的行数。
    - qk_cols：Q/K 共享的列数。
    - kv_rows：K/V 共享的行数。
    - vo_cols：V/O 共享的列数。
    - `*_row_stride`：对应矩阵的行下标加 1 时，指针跨过的元素数。
    - `*_col_stride`：对应矩阵的列下标加 1 时，指针跨过的元素数。
    - scale：Score 缩放系数。
    - `BLOCK_QO_ROWS / BLOCK_QK_COLS / BLOCK_KV_ROWS / BLOCK_VO_COLS`：
      上述四条逻辑轴对应的 Tile 大小。

    输出：
    - o_ptr：FP16 `O[qo_rows, vo_cols]`，语义为
      `softmax((Q @ K.T) * scale) @ V`。
    - lse_ptr：FP32 `LSE[qo_rows]`，保存每个输出行缩放后 Score 的
      `logsumexp`，也是 production forward 常为 backward 保留的统计量。

    所有权与不变量：
    - Grid 第 0 维的一个 Program Instance 独占连续 BLOCK_QO_ROWS 个 Q 候选行。
    - 它顺序遍历全部 K/V Tile，在同一 Program 内保留 FP32 m/l/acc 状态。
    - 无效 Query 行不得读写；无效 Key 位置不得参与 Score、Softmax 或 acc。
    - 本实验不包含 causal、multi-head/GQA、dropout、backward 或 sparse index。

    二维寻址、Mask、QK、m/l/acc 在线更新、重标定和最终写回由 learner 实现。
    """

    # program_id：标量整数。它决定本 Program 拥有哪一组 Q/O 行。
    program_id = tl.program_id(axis=0)

    # 在线 Softmax 跨 K/V Tile 保留的三个 FP32 状态：
    m_old = tl.full(                                                                            # FP32 [BLOCK_QO_ROWS]
        shape=(BLOCK_QO_ROWS,),
        value=float("-inf"),    
        dtype=tl.float32    
    )   
    l_old = tl.full(                                                                            # FP32 [BLOCK_QO_ROWS]
        shape=(BLOCK_QO_ROWS,),
        value=0.0,  
        dtype=tl.float32    
    )   
    acc_old = tl.full(                                                                          # FP32 [BLOCK_QO_ROWS, BLOCK_VO_COLS] 
        shape=(BLOCK_QO_ROWS, BLOCK_VO_COLS),
        value=0.0,  
        dtype=tl.float32    
    )   

    # 构造 Q Tile：Q[QO_ROWS, QK_COLS] 中归属本 Program 的 [16, 64] 区域。
    # q_row/col_index 是整数下标 Tensor；q_row/col_mask 是同 Shape 的布尔 Tensor。
    q_row_index = program_id * BLOCK_QO_ROWS + tl.arange(0, BLOCK_QO_ROWS)                      # [BLOCK_QO_ROWS]
    q_row_mask = q_row_index < qo_rows                                                          # [BLOCK_QO_ROWS]

    q_col_index = tl.arange(0, BLOCK_QK_COLS)                                                   # [BLOCK_QK_COLS]
    q_col_mask = q_col_index < qk_cols                                                          # [BLOCK_QK_COLS]

    q_offset = q_row_index[:, None] * q_row_stride + q_col_index[None, :] * q_col_stride        # [BLOCK_QO_ROWS, BLOCK_QK_COLS]
    q_mask = q_row_mask[:, None] & q_col_mask[None, :]                                          # [BLOCK_QO_ROWS, BLOCK_QK_COLS]
    q_value = tl.load(                                                                          # FP16 [BLOCK_QO_ROWS, BLOCK_QK_COLS]
        pointer=q_ptr+q_offset,     
        mask=q_mask,    
        other=0.0   
    )   

    # 顺序遍历 K/V 的行轴；每轮处理同一组 BLOCK_KV_ROWS 个 K/V 位置。
    for k_start in tl.range(0, kv_rows, BLOCK_KV_ROWS): 

        # 非转置读取版本    
        # k_row_index = k_start + tl.arange(0, BLOCK_KV_ROWS)
        # k_row_mask = k_row_index < kv_rows

        # k_col_index = tl.arange(0, BLOCK_QK_COLS)
        # k_col_mask = k_col_index < qk_cols

        # k_offset = k_row_index[:, None] * k_row_stride + k_col_index[None, :] * k_col_stride
        # k_mask = k_row_mask[:, None] & k_col_mask[None, :]    

        # k_value = tl.load(    
        #     pointer=k_ptr+k_offset,   
        #     mask=k_mask,  
        #     other=0.0 
        # ) 

        # 从原始 K[kv_rows, qk_cols] 取值，但构造成便于 Q @ Kᵀ 的逻辑 Tile。
        # 原始 K Tile 是 [BLOCK_KV_ROWS, BLOCK_QK_COLS]；
        # kt_value 的逻辑 Shape 是 [BLOCK_QK_COLS, BLOCK_KV_ROWS]。
        k_row_index = k_start + tl.arange(0, BLOCK_KV_ROWS)                                     # [BLOCK_KV_ROWS]
        k_row_mask = k_row_index < kv_rows                                                      # [BLOCK_KV_ROWS]

        k_col_index = tl.arange(0, BLOCK_QK_COLS)                                               # [BLOCK_QK_COLS]
        k_col_mask = k_col_index < qk_cols                                                      # [BLOCK_QK_COLS]

        kt_offset = k_row_index[None, :] * k_row_stride + k_col_index[:, None] * k_col_stride   # integer [BLOCK_QK_COLS, BLOCK_KV_ROWS]
        kt_mask = k_row_mask[None, :] & k_col_mask[:, None]                                     # [BLOCK_QK_COLS, BLOCK_KV_ROWS]

        kt_value = tl.load(                                                                     # FP16 [BLOCK_QK_COLS, BLOCK_KV_ROWS]
            pointer=k_ptr+kt_offset, 
            mask=kt_mask, 
            other=0.0
        )

        # Q @ Kᵀ：FP16 @ FP16，tl.dot 默认生成 FP32 累加结果，再乘 FP32 scale。
        # Shape：[16, 64] @ [64, 32] -> [16, 32]。
        score = tl.dot(q_value, kt_value) * scale                                               # FP32 [BLOCK_QO_ROWS, BLOCK_KV_ROWS]

        # Score Mask 同时要求 Q 行和 K/V 位置合法。无效 Score 置为 -inf，不参与 Softmax。
        score_mask = q_row_mask[:, None] & k_row_mask[None, :]                                  # [BLOCK_QO_ROWS, BLOCK_KV_ROWS]
        safe_score = tl.where(                                                                  # FP32 [BLOCK_QO_ROWS, BLOCK_KV_ROWS]
            condition=score_mask,
            x=score,
            y=float("-inf")
        )

        # 每行当前 Tile 最大值与历史最大值合并，得到新的稳定标尺。
        score_row_max = tl.max(safe_score, axis=1)                                              # FP32 [BLOCK_QO_ROWS]
        m_new = tl.maximum(score_row_max, m_old)                                                # FP32 [BLOCK_QO_ROWS]

        # 当前 Tile 在 m_new 标尺下的未归一化权重；它还不是最终 Softmax 概率。
        p_domin = tl.exp(safe_score - m_new[:, None])                                           # FP32 [BLOCK_QO_ROWS, BLOCK_KV_ROWS]

        # alpha 将旧 l/acc 从 m_old 标尺重标定到 m_new 标尺。
        alpha = tl.exp(m_old - m_new)                                                           # FP32 [BLOCK_QO_ROWS]

        # 更新每行指数和：先缩放历史和，再加入当前 Tile 的和。
        p_row_sum = tl.sum(p_domin, axis=1)                                                     # FP32 [BLOCK_QO_ROWS]
        l_new = alpha * l_old + p_row_sum                                                       # FP32 [BLOCK_QO_ROWS]
        
        # 加载与当前 K Tile 共享同一组 kv_rows 的 V Tile。
        # V Tile Shape：[BLOCK_KV_ROWS, BLOCK_VO_COLS] = [32, 32]。
        v_row_index = k_start + tl.arange(0, BLOCK_KV_ROWS)                                     # [BLOCK_KV_ROWS]
        v_row_mask = v_row_index < kv_rows                                                      # [BLOCK_KV_ROWS]

        v_col_index = tl.arange(0, BLOCK_VO_COLS)                                               # [BLOCK_VO_COLS]
        v_col_mask = v_col_index < vo_cols                                                      # [BLOCK_VO_COLS]

        v_offset = v_row_index[:, None] * v_row_stride + v_col_index[None, :] * v_col_stride    # [BLOCK_KV_ROWS, BLOCK_VO_COLS]
        v_mask = v_row_mask[:, None] & v_col_mask[None, :]                                      # [BLOCK_KV_ROWS, BLOCK_VO_COLS]

        v_value = tl.load(                                                                      # FP16 [BLOCK_KV_ROWS, BLOCK_VO_COLS]
            pointer=v_ptr+v_offset, 
            mask=v_mask, 
            other=0.0
        )

        # 函数需保证 DTYPE LHS==RHS，为dot准备低精度版本。
        p_domin_fp16 = p_domin.to(dtype=tl.float16)                                             # FP16 [BLOCK_QO_ROWS, BLOCK_KV_COLS]
        acc_new = alpha[:, None] * acc_old + tl.dot(p_domin_fp16, v_value)                      # FP32 [BLOCK_QO_ROWS, BLOCK_VO_COLS]

        # 推进循环状态；这里是 Program 内部状态更新，不是写入显存。
        m_old = m_new
        l_old = l_new
        acc_old = acc_new

    o_value = acc_old / l_old[:, None]                                                          # FP32 [BLOCK_QO_ROWS, BLOCK_VO_COLS]

    o_row_index = program_id * BLOCK_QO_ROWS + tl.arange(0, BLOCK_QO_ROWS)                      # [BLOCK_QO_ROWS]
    o_row_mask = o_row_index < qo_rows                                                          # [BLOCK_QO_ROWS]

    o_col_index = tl.arange(0, BLOCK_VO_COLS)                                                   # [BLOCK_VO_COLS]
    o_col_mask = o_col_index < vo_cols                                                          # [BLOCK_VO_COLS]

    o_offset = o_row_index[:, None] * o_row_stride + o_col_index[None, :] * o_col_stride        # [BLOCK_QO_ROWS, BLOCK_VO_COLS]
    o_mask = o_row_mask[:, None] & o_col_mask[None, :]                                          # [BLOCK_QO_ROWS, BLOCK_VO_COLS]
    tl.store(
        pointer=o_ptr+o_offset,
        value=o_value,
        mask=o_mask
    )

    lse_value = m_old + tl.log(l_old)                                                           # FP32 [BLOCK_QO_ROWS]

    lse_row_index = program_id * BLOCK_QO_ROWS + tl.arange(0, BLOCK_QO_ROWS)                    # [BLOCK_QO_ROWS]
    lse_offset = lse_row_index * 1
    lse_row_mask = lse_row_index < qo_rows                                                      # [BLOCK_QO_ROWS]
    tl.store(
        pointer=lse_ptr+lse_offset,
        value=lse_value,
        mask=lse_row_mask
    )


    


def make_inputs(
    qo_rows: int,
    kv_rows: int,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """在 CPU 上可重复地生成指定 Shape 输入，再转成 CUDA FP16 Tensor。"""

    generator = torch.Generator(device="cpu").manual_seed(seed)
    q_cpu = torch.randn((qo_rows, QK_COLS), generator=generator, dtype=torch.float32) * 0.5
    k_cpu = torch.randn((kv_rows, QK_COLS), generator=generator, dtype=torch.float32) * 0.5
    v_cpu = torch.randn((kv_rows, VO_COLS), generator=generator, dtype=torch.float32) * 0.5
    return (
        q_cpu.to(device="cuda", dtype=torch.float16),
        k_cpu.to(device="cuda", dtype=torch.float16),
        v_cpu.to(device="cuda", dtype=torch.float16),
    )


def make_late_max_inputs() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """构造后续 Tile 的最大 Score 大幅上升的定向稳定性输入。"""

    qo_rows = BLOCK_QO_ROWS
    kv_rows = 70
    q_cpu = torch.zeros((qo_rows, QK_COLS), dtype=torch.float32)
    k_cpu = torch.zeros((kv_rows, QK_COLS), dtype=torch.float32)
    v_cpu = torch.empty((kv_rows, VO_COLS), dtype=torch.float32)

    # scale=1/sqrt(64)=1/8；仅第 0 列非零，因此 100 * (+/-80) / 8 = +/-1000。
    q_cpu[:, 0] = 100.0
    k_cpu[:BLOCK_KV_ROWS, 0] = -80.0
    k_cpu[BLOCK_KV_ROWS:2 * BLOCK_KV_ROWS, 0] = 0.0
    k_cpu[2 * BLOCK_KV_ROWS:, 0] = 80.0

    # 三个 Tile 使用不同常数 V，使最终 O 可手推。
    v_cpu[:BLOCK_KV_ROWS, :] = -1.0
    v_cpu[BLOCK_KV_ROWS:2 * BLOCK_KV_ROWS, :] = 2.0
    v_cpu[2 * BLOCK_KV_ROWS:, :] = 3.0

    return (
        q_cpu.to(device="cuda", dtype=torch.float16),
        k_cpu.to(device="cuda", dtype=torch.float16),
        v_cpu.to(device="cuda", dtype=torch.float16),
    )


def run_shape_case(
    case_name: str,
    qo_rows: int,
    kv_rows: int,
    seed: int,
) -> None:
    """运行一个 Shape case，对完整 O/LSE 执行独立 PyTorch Reference 校验。"""

    q, k, v = make_inputs(qo_rows=qo_rows, kv_rows=kv_rows, seed=seed)
    o = torch.full((qo_rows, VO_COLS), float("nan"), device="cuda", dtype=torch.float16)
    lse = torch.full((qo_rows,), float("nan"), device="cuda", dtype=torch.float32)
    scale = 1.0 / math.sqrt(QK_COLS)

    # Reference 刻意使用独立的 PyTorch 算子，并在 FP32 中形成 Score/Softmax/累加。
    reference_scores = torch.matmul(q.float(), k.float().transpose(0, 1)) * scale
    reference_probabilities = torch.softmax(reference_scores, dim=1)
    reference_o_fp32 = torch.matmul(reference_probabilities, v.float())
    reference_o = reference_o_fp32.to(torch.float16)
    reference_lse = torch.logsumexp(reference_scores, dim=1)

    grid = (int(triton.cdiv(qo_rows, BLOCK_QO_ROWS)),)
    sample_q_rows = sorted(
        {
            0,
            min(BLOCK_QO_ROWS - 1, qo_rows - 1),
            min(BLOCK_QO_ROWS, qo_rows - 1),
            qo_rows - 1,
        }
    )
    sample_cols = min(4, VO_COLS)

    print(f"case_begin={case_name}")
    print(
        f"qo_rows={qo_rows}, kv_rows={kv_rows}, seed={seed}, grid={grid}, "
        f"Q_shape={tuple(q.shape)}, K_shape={tuple(k.shape)}, "
        f"V_shape={tuple(v.shape)}, O_shape={tuple(o.shape)}"
    )
    print(
        f"Q_stride={q.stride()}, K_stride={k.stride()}, "
        f"V_stride={v.stride()}, O_stride={o.stride()}"
    )

    dense_fa2_forward_kernel[grid](
        q,
        k,
        v,
        o,
        lse,
        qo_rows,
        QK_COLS,
        kv_rows,
        VO_COLS,
        q.stride(0),
        q.stride(1),
        k.stride(0),
        k.stride(1),
        v.stride(0),
        v.stride(1),
        o.stride(0),
        o.stride(1),
        scale,
        BLOCK_QO_ROWS=BLOCK_QO_ROWS,
        BLOCK_QK_COLS=BLOCK_QK_COLS,
        BLOCK_KV_ROWS=BLOCK_KV_ROWS,
        BLOCK_VO_COLS=BLOCK_VO_COLS,
        num_warps=NUM_WARPS,  # pyright: ignore[reportCallIssue]
    )
    torch.cuda.synchronize()

    o_abs_error = torch.abs(o.float() - reference_o_fp32)
    lse_abs_error = torch.abs(lse - reference_lse)
    o_elementwise_close = torch.isclose(o, reference_o, rtol=O_RTOL, atol=O_ATOL)
    lse_elementwise_close = torch.isclose(
        lse,
        reference_lse,
        rtol=LSE_RTOL,
        atol=LSE_ATOL,
    )
    o_mismatch_indices = torch.nonzero(~o_elementwise_close, as_tuple=False)
    lse_mismatch_rows = torch.nonzero(
        ~lse_elementwise_close,
        as_tuple=False,
    ).flatten()

    print(f"sample_q_rows={sample_q_rows}, sample_cols={sample_cols}")
    print(f"kernel_o_sample={o[sample_q_rows, :sample_cols]}")
    print(f"torch_reference_o_fp32_sample={reference_o_fp32[sample_q_rows, :sample_cols]}")
    print(f"kernel_lse_sample={lse[sample_q_rows]}")
    print(f"torch_reference_lse_sample={reference_lse[sample_q_rows]}")
    print(f"o_mismatch_count={o_mismatch_indices.shape[0]}")
    print(f"o_mismatch_indices_first_16={o_mismatch_indices[:16]}")
    print(f"o_max_abs_error={torch.max(o_abs_error)}")
    print(f"lse_mismatch_count={lse_mismatch_rows.shape[0]}")
    print(f"lse_mismatch_rows_first_16={lse_mismatch_rows[:16]}")
    print(f"lse_max_abs_error={torch.max(lse_abs_error)}")

    torch.testing.assert_close(o, reference_o, rtol=O_RTOL, atol=O_ATOL)
    torch.testing.assert_close(
        lse,
        reference_lse,
        rtol=LSE_RTOL,
        atol=LSE_ATOL,
    )
    print(f"case_end={case_name}, status=PASS")


def run_late_max_rescale_case() -> None:
    """验证后续 K/V Tile 出现极大新最大值时的 m/l/acc 重标定。"""

    case_name = "late_max_rescale"
    qo_rows = BLOCK_QO_ROWS
    kv_rows = 70
    q, k, v = make_late_max_inputs()
    o = torch.full((qo_rows, VO_COLS), float("nan"), device="cuda", dtype=torch.float16)
    lse = torch.full((qo_rows,), float("nan"), device="cuda", dtype=torch.float32)
    scale = 1.0 / math.sqrt(QK_COLS)

    reference_scores = torch.matmul(q.float(), k.float().transpose(0, 1)) * scale
    reference_probabilities = torch.softmax(reference_scores, dim=1)
    reference_o_fp32 = torch.matmul(reference_probabilities, v.float())
    reference_o = reference_o_fp32.to(torch.float16)
    reference_lse = torch.logsumexp(reference_scores, dim=1)
    reference_probability_mass_by_tile = torch.stack(
        (
            reference_probabilities[0, :BLOCK_KV_ROWS].sum(),
            reference_probabilities[0, BLOCK_KV_ROWS:2 * BLOCK_KV_ROWS].sum(),
            reference_probabilities[0, 2 * BLOCK_KV_ROWS:].sum(),
        )
    )
    grid = (int(triton.cdiv(qo_rows, BLOCK_QO_ROWS)),)

    print(f"case_begin={case_name}")
    print(
        f"qo_rows={qo_rows}, kv_rows={kv_rows}, grid={grid}, "
        "designed_tile_scores=(-1000, 0, 1000), designed_tile_values=(-1, 2, 3)"
    )
    print(
        "reference_score_samples_row0="
        f"{reference_scores[0, [0, BLOCK_KV_ROWS, 2 * BLOCK_KV_ROWS]]}"
    )
    print(f"reference_probability_mass_by_tile_row0={reference_probability_mass_by_tile}")

    dense_fa2_forward_kernel[grid](
        q,
        k,
        v,
        o,
        lse,
        qo_rows,
        QK_COLS,
        kv_rows,
        VO_COLS,
        q.stride(0),
        q.stride(1),
        k.stride(0),
        k.stride(1),
        v.stride(0),
        v.stride(1),
        o.stride(0),
        o.stride(1),
        scale,
        BLOCK_QO_ROWS=BLOCK_QO_ROWS,
        BLOCK_QK_COLS=BLOCK_QK_COLS,
        BLOCK_KV_ROWS=BLOCK_KV_ROWS,
        BLOCK_VO_COLS=BLOCK_VO_COLS,
        num_warps=NUM_WARPS,  # pyright: ignore[reportCallIssue]
    )
    torch.cuda.synchronize()

    o_abs_error = torch.abs(o.float() - reference_o_fp32)
    lse_abs_error = torch.abs(lse - reference_lse)
    o_elementwise_close = torch.isclose(o, reference_o, rtol=O_RTOL, atol=O_ATOL)
    lse_elementwise_close = torch.isclose(
        lse,
        reference_lse,
        rtol=LSE_RTOL,
        atol=LSE_ATOL,
    )
    o_mismatch_indices = torch.nonzero(~o_elementwise_close, as_tuple=False)
    lse_mismatch_rows = torch.nonzero(
        ~lse_elementwise_close,
        as_tuple=False,
    ).flatten()

    print(f"manual_expected_o=3.0")
    print(f"kernel_o_row0_head={o[0, :4]}")
    print(f"torch_reference_o_fp32_row0_head={reference_o_fp32[0, :4]}")
    print(f"manual_expected_lse={1000.0 + math.log(6.0)}")
    print(f"kernel_lse_row0={lse[0]}")
    print(f"torch_reference_lse_row0={reference_lse[0]}")
    print(f"o_mismatch_count={o_mismatch_indices.shape[0]}")
    print(f"o_mismatch_indices_first_16={o_mismatch_indices[:16]}")
    print(f"o_max_abs_error={torch.max(o_abs_error)}")
    print(f"lse_mismatch_count={lse_mismatch_rows.shape[0]}")
    print(f"lse_mismatch_rows_first_16={lse_mismatch_rows[:16]}")
    print(f"lse_max_abs_error={torch.max(lse_abs_error)}")

    torch.testing.assert_close(o, reference_o, rtol=O_RTOL, atol=O_ATOL)
    torch.testing.assert_close(
        lse,
        reference_lse,
        rtol=LSE_RTOL,
        atol=LSE_ATOL,
    )
    print(f"case_end={case_name}, status=PASS")


def main() -> None:
    torch.set_printoptions(
        threshold=64,
        edgeitems=2,
        linewidth=160,
        precision=8,
    )

    print(f"torch_version={torch.__version__}")
    print(f"torch_cuda_version={torch.version.cuda}")
    print(f"triton_version={triton.__version__}")
    print(f"cuda_available={torch.cuda.is_available()}")
    if not torch.cuda.is_available():
        raise RuntimeError("当前 PyTorch 看不到 CUDA GPU；停止，不安装或升级依赖。")

    print(f"device_name={torch.cuda.get_device_name(0)}")
    print(f"device_capability={torch.cuda.get_device_capability(0)}")
    print(
        f"QK_COLS={QK_COLS}, VO_COLS={VO_COLS}, "
        f"BLOCK_QO_ROWS={BLOCK_QO_ROWS}, BLOCK_KV_ROWS={BLOCK_KV_ROWS}, "
        f"num_warps={NUM_WARPS}"
    )
    print(f"shape_cases={SHAPE_CASES}")

    for case_index, (case_name, qo_rows, kv_rows) in enumerate(SHAPE_CASES):
        run_shape_case(
            case_name=case_name,
            qo_rows=qo_rows,
            kv_rows=kv_rows,
            seed=20261103 + case_index,
        )

    print(f"all_shape_cases_passed={len(SHAPE_CASES)}")
    run_late_max_rescale_case()
    print("all_correctness_cases_passed=True")


if __name__ == "__main__":
    main()
