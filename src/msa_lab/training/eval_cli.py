from __future__ import annotations

import argparse
import torch

from msa_lab.config import ExperimentConfig
from msa_lab.model.tiny_lm import TinyCausalLM
from msa_lab.training.eval import evaluate_increment_task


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
    generator = torch.Generator(device="cpu").manual_seed(cfg.train.seed + 10_001)
    print(evaluate_increment_task(model, cfg, batches=cfg.train.eval_batches, generator=generator, device=device))


if __name__ == "__main__":
    main()
