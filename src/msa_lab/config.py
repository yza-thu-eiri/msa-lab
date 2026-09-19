from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import json
from typing import Any


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int = 128
    max_seq_len: int = 64
    d_model: int = 128
    n_layers: int = 2
    n_q_heads: int = 4
    n_kv_heads: int = 2
    d_ff: int = 256
    dropout: float = 0.0
    attention_backend: str = "dense_sdpa"

    def validate(self) -> None:
        if self.vocab_size < 8:
            raise ValueError("vocab_size must be >= 8")
        if self.max_seq_len < 2:
            raise ValueError("max_seq_len must be >= 2")
        if self.d_model % self.n_q_heads != 0:
            raise ValueError("d_model must be divisible by n_q_heads")
        if self.n_q_heads % self.n_kv_heads != 0:
            raise ValueError("n_q_heads must be divisible by n_kv_heads")
        if self.d_ff < self.d_model:
            raise ValueError("d_ff should be at least d_model")
        if not (0.0 <= self.dropout < 1.0):
            raise ValueError("dropout must be in [0, 1)")
        if not self.attention_backend:
            raise ValueError("attention_backend must be non-empty")


@dataclass(frozen=True)
class TrainConfig:
    seed: int = 1337
    device: str = "cpu"
    dtype: str = "float32"
    batch_size: int = 4
    seq_len: int = 32
    steps: int = 20
    warmup_steps: int = 0
    learning_rate: float = 3e-4
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    log_every: int = 1
    eval_every: int = 0
    eval_batches: int = 4
    checkpoint_every: int = 10
    run_dir: str = "runs/dense_smoke"
    resume_from: str | None = None

    def validate(self, model: ModelConfig) -> None:
        if self.seq_len > model.max_seq_len:
            raise ValueError("seq_len exceeds model.max_seq_len")
        if self.batch_size < 1 or self.steps < 1:
            raise ValueError("batch_size and steps must be positive")
        if self.warmup_steps < 0:
            raise ValueError("warmup_steps must be non-negative")
        if self.dtype not in {"float32", "float16", "bfloat16"}:
            raise ValueError(f"unsupported dtype: {self.dtype}")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if self.log_every < 1 or self.checkpoint_every < 1:
            raise ValueError("log/checkpoint cadence must be positive")
        if self.eval_every < 0 or self.eval_batches < 1:
            raise ValueError("invalid evaluation cadence")


@dataclass(frozen=True)
class ExperimentConfig:
    model: ModelConfig = ModelConfig()
    train: TrainConfig = TrainConfig()

    def validate(self) -> None:
        self.model.validate()
        self.train.validate(self.model)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ExperimentConfig":
        cfg = cls(
            model=ModelConfig(**data.get("model", {})),
            train=TrainConfig(**data.get("train", {})),
        )
        cfg.validate()
        return cfg

    @classmethod
    def load(cls, path: str | Path) -> "ExperimentConfig":
        with Path(path).open("r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)


def assert_resume_compatible(current: ExperimentConfig, saved: dict[str, Any]) -> None:
    saved_cfg = ExperimentConfig.from_dict(saved)
    if current.model != saved_cfg.model:
        raise ValueError("resume model configuration differs from checkpoint")

    # These fields determine the actual data stream or optimizer trajectory and
    # therefore must remain identical across an exact resume. Operational fields
    # such as steps, run_dir, logging cadence and checkpoint cadence may change.
    fields = (
        "seed",
        "device",
        "dtype",
        "batch_size",
        "seq_len",
        "warmup_steps",
        "learning_rate",
        "weight_decay",
        "grad_clip",
    )
    mismatches = [
        name
        for name in fields
        if getattr(current.train, name) != getattr(saved_cfg.train, name)
    ]
    if mismatches:
        raise ValueError(f"resume training contract differs: {mismatches}")
