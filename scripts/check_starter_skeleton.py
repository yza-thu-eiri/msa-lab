from __future__ import annotations

import ast
import inspect
import textwrap
from collections.abc import Callable
from dataclasses import fields, is_dataclass

from msa_lab.backends.base import AttentionOutput
from msa_lab.contracts.support import block_ids_to_group_mask, validate_fixed_block_ids
from msa_lab.reference.gathered_sparse import gathered_sparse_gqa
from msa_lab.reference.gathered_sparse_backward import (
    AttentionGradients,
    gathered_sparse_gqa_backward,
)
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


def _annotation_name(annotation: object) -> str:
    if isinstance(annotation, str):
        return annotation.rsplit(".", 1)[-1]
    return getattr(annotation, "__name__", str(annotation))


def _check_signature(
    function: Callable[..., object],
    *,
    expected_names: tuple[str, ...],
    keyword_only: tuple[str, ...],
    expected_return: str,
) -> None:
    signature = inspect.signature(function)
    actual_names = tuple(signature.parameters)
    if actual_names != expected_names:
        raise SystemExit(
            f"{function.__name__} signature parameters {actual_names!r}; "
            f"expected {expected_names!r}"
        )
    actual_keyword_only = tuple(
        name
        for name, parameter in signature.parameters.items()
        if parameter.kind is inspect.Parameter.KEYWORD_ONLY
    )
    if actual_keyword_only != keyword_only:
        raise SystemExit(
            f"{function.__name__} keyword-only parameters {actual_keyword_only!r}; "
            f"expected {keyword_only!r}"
        )
    actual_return = _annotation_name(signature.return_annotation)
    if actual_return != expected_return:
        raise SystemExit(
            f"{function.__name__} return annotation {actual_return!r}; "
            f"expected {expected_return!r}"
        )
    if (
        "grad_lse" in signature.parameters
        and signature.parameters["grad_lse"].default is not None
    ):
        raise SystemExit("gathered_sparse_gqa_backward grad_lse must default to None")


def _check_dataclass_fields(cls: type, expected: tuple[str, ...]) -> None:
    if not is_dataclass(cls):
        raise SystemExit(f"{cls.__name__} must remain a dataclass")
    actual = tuple(item.name for item in fields(cls))
    if actual != expected:
        raise SystemExit(
            f"{cls.__name__} fields {actual!r}; expected {expected!r}"
        )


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

    _check_signature(
        validate_fixed_block_ids,
        expected_names=("block_ids", "seq_len", "block_size"),
        keyword_only=("seq_len", "block_size"),
        expected_return="None",
    )
    _check_signature(
        block_ids_to_group_mask,
        expected_names=("block_ids", "seq_len", "block_size"),
        keyword_only=("seq_len", "block_size"),
        expected_return="Tensor",
    )
    _check_signature(
        masked_dense_gqa,
        expected_names=("q", "k", "v", "block_ids", "block_size"),
        keyword_only=("block_size",),
        expected_return="AttentionOutput",
    )
    _check_signature(
        gathered_sparse_gqa,
        expected_names=("q", "k", "v", "block_ids", "block_size"),
        keyword_only=("block_size",),
        expected_return="AttentionOutput",
    )
    _check_signature(
        gathered_sparse_gqa_backward,
        expected_names=("q", "k", "v", "block_ids", "grad_output", "grad_lse", "block_size"),
        keyword_only=("block_size",),
        expected_return="AttentionGradients",
    )
    _check_dataclass_fields(AttentionOutput, ("output", "lse", "aux"))
    _check_dataclass_fields(AttentionGradients, ("dq", "dk", "dv"))

    print("Expected Phase 1 public interfaces and skeleton placeholders confirmed:")
    for name, _ in targets:
        print(f"- {name}")
    print("- AttentionOutput fields: output, lse, aux")
    print("- AttentionGradients fields: dq, dk, dv")


if __name__ == "__main__":
    main()
