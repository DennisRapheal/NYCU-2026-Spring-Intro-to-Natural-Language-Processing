from __future__ import annotations

import argparse

import wandb

from model.config import load_config
from model.sft_trainer import SFTTrainerRunner


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run QLoRA SFT training.")
    parser.add_argument("--config", type=str, required=True, help="Path to config YAML.")
    parser.add_argument("--project", type=str, default="inlp-hw2-judge")
    parser.add_argument("--name", type=str, default=None)
    parser.add_argument("--group", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    import torch
    print(torch.cuda.is_available())
    print(torch.cuda.device_count())
    args = parse_args()
    cfg = load_config(args.config)

    runner = SFTTrainerRunner(cfg)

    wandb.init(
        project=args.project,
        name=args.name,
        group=args.group,
        config=runner.get_state_summary()["config"],
    )

    try:
        runner.run()
    finally:
        wandb.finish()


if __name__ == "__main__":
    main()