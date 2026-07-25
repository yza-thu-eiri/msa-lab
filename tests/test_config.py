import pytest

from msa_lab.config import ExperimentConfig, ModelConfig, TrainConfig


def test_default_config_validates() -> None:
    ExperimentConfig().validate()


def test_invalid_gqa_ratio_rejected() -> None:
    cfg = ModelConfig(d_model=96, n_q_heads=6, n_kv_heads=4)
    with pytest.raises(ValueError, match="n_q_heads"):
        cfg.validate()


def test_seq_len_must_fit_model() -> None:
    cfg = ExperimentConfig(
        model=ModelConfig(max_seq_len=8),
        train=TrainConfig(seq_len=9),
    )
    with pytest.raises(ValueError, match="max_seq_len"):
        cfg.validate()
