from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import torch


@dataclass
class AttentionOutput:
    output: torch.Tensor
    lse: torch.Tensor | None = None
    aux: dict[str, torch.Tensor] = field(default_factory=dict)


class AttentionBackend(Protocol):
    """Dense seed contract.

    Phase 1 will deliberately refactor this contract after the learner has defined
    fixed-selection semantics. The seed does not guess a sparse metadata type.
    """

    name: str

    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        causal: bool,
        return_lse: bool = False,
        return_aux: bool = False,
    ) -> AttentionOutput:
        ...
