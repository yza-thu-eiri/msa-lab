from __future__ import annotations


def main_mode_for_step(global_step: int, warmup_steps: int) -> str:
    output: str
    if global_step < warmup_steps:
        output = "full"
    else:
        output = "sparse"

    return output
