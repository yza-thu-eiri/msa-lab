from __future__ import annotations

import argparse

from msa_lab.config import ExperimentConfig
from msa_lab.training.engine import train


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the msa_lab dense seed trainer.")
    parser.add_argument("--config", required=True, help="Path to JSON config.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    result = train(ExperimentConfig.load(args.config))
    print(
        {
            "final_step": result.final_step,
            "final_loss": result.final_loss,
            "tokens_seen": result.tokens_seen,
            "checkpoint": str(result.checkpoint_path),
        }
    )


if __name__ == "__main__":
    main()
