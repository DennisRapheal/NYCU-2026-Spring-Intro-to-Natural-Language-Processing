from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import yaml


@dataclass
class TrainConfig:
    model_name: str
    train_path: str
    output_dir: str

    val_ratio: float = 0.1
    seed: int = 42
    max_length: int = 2048

    per_device_train_batch_size: int = 2
    per_device_eval_batch_size: int = 2
    gradient_accumulation_steps: int = 8
    num_train_epochs: float = 2.0
    learning_rate: float = 2e-4
    weight_decay: float = 0.0
    warmup_steps: float = 20
    logging_steps: int = 10
    # save_strategy: str = "epoch"
    # eval_strategy: str = "no"
    eval_steps: int = 100
    save_steps: int = 100
    save_total_limit: int = 2
    optim: str = "adamw"
    lr_scheduler_type: str = "cosine"
    use_cot: bool = False

    bf16: bool = True
    fp16: bool = False
    gradient_checkpointing: bool = True

    load_in_4bit: bool = True
    bnb_4bit_quant_type: str = "nf4"
    bnb_4bit_use_double_quant: bool = True
    bnb_4bit_compute_dtype: str = "bfloat16"

    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_bias: str = "none"
    lora_task_type: str = "CAUSAL_LM"
    target_modules: list[str] | None = None

    report_to: str = "none"


def load_config(path: str) -> TrainConfig:
    with open(path, "r", encoding="utf-8") as f:
        raw: dict[str, Any] = yaml.safe_load(f)

    if raw.get("target_modules") is None:
        raw["target_modules"] = [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]

    return TrainConfig(**raw)