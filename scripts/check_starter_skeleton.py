from __future__ import annotations

import ast
import inspect
import textwrap
from collections.abc import Callable

from msa_lab.contracts.support import block_ids_to_group_mask, validate_fixed_block_ids
from msa_lab.reference.gathered_sparse import gathered_sparse_gqa
from msa_lab.reference.gathered_sparse_backward import gathered_sparse_gqa_backward
from msa_lab.reference.masked_dense import masked_dense_gqa


def _starts_with_not_implemented(function: Callable[..., object]) -> bool:
    """Check the initial placeholder without executing learner-owned code."""
    source = textwrap.dedent(inspect.getsource(function))
    module = ast.parse(source)
    function_node = next(
        node for node in module.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    )
    body = list(function_node.body)
    if (
        body
        and isinstance(body[0], ast.Expr)
        and isinstance(body[0].value, ast.Constant)
        and isinstance(body[0].value.value, str)
    ):
        body.pop(0)
    if not body or not isinstance(body[0], ast.Raise) or body[0].exc is None:
        return False
    exception = body[0].exc
    if isinstance(exception, ast.Name):
        return exception.id == "NotImplementedError"
    if isinstance(exception, ast.Call) and isinstance(exception.func, ast.Name):
        return exception.func.id == "NotImplementedError"
    return False


def main() -> None:
    targets = (
        ("P1-C01 validate_fixed_block_ids", validate_fixed_block_ids),
        ("P1-C01 block_ids_to_group_mask", block_ids_to_group_mask),
        ("P1-C02 masked_dense_gqa", masked_dense_gqa),
        ("P1-C03 gathered_sparse_gqa", gathered_sparse_gqa),
        ("P1-C04 gathered_sparse_gqa_backward", gathered_sparse_gqa_backward),
    )
    missing = [
        name
        for name, function in targets
        if not _starts_with_not_implemented(function)
    ]
    if missing:
        raise SystemExit(
            "Starter skeleton check failed; expected initial placeholders were not found for: "
            + ", ".join(missing)
        )
    print("Expected Phase 1 skeleton placeholders confirmed:")
    for name, _ in targets:
        print(f"- {name}")


if __name__ == "__main__":
    main()
