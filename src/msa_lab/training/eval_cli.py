from __future__ import annotations

import argparse
from pathlib import Path
import torch

from msa_lab.config import ExperimentConfig
from msa_lab.data.tiny_shakespeare import CharTokenizer, load_tiny_shakespeare_text, split_train_valid
from msa_lab.model.tiny_lm import TinyCausalLM
from msa_lab.training.eval import evaluate_increment_task, evaluate_token_stream
from msa_lab.training.mode import main_mode_for_step


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    args = parser.parse_args()
    cfg = ExperimentConfig.load(args.config)
    device = torch.device(cfg.train.device)
    model = TinyCausalLM(cfg.model).to(device)
    payload = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(payload["model"])
    main_mode = main_mode_for_step(
        payload["trainer_state"]["global_step"],
        cfg.train.warmup_steps,
    )
    if cfg.train.corpus_path is None:
        generator = torch.Generator(device="cpu").manual_seed(cfg.train.seed + 10_001)
        result = evaluate_increment_task(
            model,
            cfg,
            batches=cfg.train.eval_batches,
            generator=generator,
            device=device,
            main_mode=main_mode,
        )
    else:
        text = load_tiny_shakespeare_text(Path(cfg.train.corpus_path))
        tokenizer = CharTokenizer.from_text(text)
        if len(tokenizer.id_to_char) != cfg.model.vocab_size:
            raise ValueError("model.vocab_size must match the Tiny Shakespeare character vocabulary")
        _, valid_token_ids = split_train_valid(
            tokenizer.encode(text),
            train_fraction=cfg.train.train_fraction,
        )
        result = evaluate_token_stream(
            model,
            valid_token_ids,
            batch_size=cfg.train.batch_size,
            seq_len=cfg.train.seq_len,
            device=device,
            main_mode=main_mode,
        )
    print(result)


if __name__ == "__main__":
    main()
