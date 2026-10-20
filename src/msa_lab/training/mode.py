from __future__ import annotations


def main_mode_for_step(global_step: int, warmup_steps: int) -> str:
    output: str
    if global_step < warmup_steps:
        output = "full"
    else:
        output = "sparse"

    return output


def main_mode_for_policy(
    global_step: int,
    warmup_steps: int,
    policy: str,
) -> str:
    """按训练策略解析 Main execution mode；scheduled 保留 C05 原语义。"""
    if policy == "full_only":
        return "full"
    if policy == "scheduled":
        return main_mode_for_step(global_step, warmup_steps)
    raise ValueError(f"unsupported main_mode_policy: {policy}")
