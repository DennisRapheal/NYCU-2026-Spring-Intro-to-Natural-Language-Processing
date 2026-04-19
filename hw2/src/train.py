from __future__ import annotations

import argparse
import os

import wandb
from accelerate import PartialState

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

    args = parse_args()
    cfg = load_config(args.config)

    state = PartialState()
    is_main_process = state.is_main_process

    if is_main_process:
        print(f"cuda_available={torch.cuda.is_available()}")
        print(f"visible_cuda_count={torch.cuda.device_count()}")
        print(f"process_index={state.process_index}")

    runner = SFTTrainerRunner(cfg)

    if is_main_process:
        wandb.init(
            project=args.project,
            name=args.name,
            group=args.group,
            config=runner.get_state_summary()["config"],
        )

    try:
        runner.run()
    finally:
        if is_main_process and wandb.run is not None:
            wandb.finish()


if __name__ == "__main__":
    main()