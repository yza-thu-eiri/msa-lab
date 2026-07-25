from __future__ import annotations

from contextlib import nullcontext
import torch

from msa_lab.config import ExperimentConfig
from msa_lab.data.synthetic import make_increment_batch
from msa_lab.model.tiny_lm import TinyCausalLM


def evaluate_increment_task(
    model: TinyCausalLM,
    config: ExperimentConfig,
    *,
    batches: int,
    generator: torch.Generator,
    device: torch.device,
) -> dict[str, float]:
    was_training = model.training
    model.eval()
    losses: list[float] = []
    correct = 0
    total = 0
    with torch.no_grad():
        for _ in range(batches):
            input_ids, labels = make_increment_batch(
                batch_size=config.train.batch_size,
                seq_len=config.train.seq_len,
                vocab_size=config.model.vocab_size,
                generator=generator,
                device=device,
            )
            output = model(input_ids, labels)
            assert output.loss is not None
            losses.append(float(output.loss.cpu()))
            predictions = output.logits.argmax(dim=-1)
            correct += int((predictions == labels).sum().item())
            total += labels.numel()
    model.train(was_training)
    return {
        "eval_loss": sum(losses) / len(losses),
        "eval_accuracy": correct / max(total, 1),
    }
