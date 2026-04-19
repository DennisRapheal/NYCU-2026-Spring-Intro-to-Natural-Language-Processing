from __future__ import annotations

import json
import random
from typing import Any

from datasets import Dataset

from .prompts import build_training_prompt_text, VERDICT_LABELS


def load_json_data(path: str) -> list[dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError("Expected the dataset file to contain a list of samples.")

    return data


def split_train_val(
    samples: list[dict[str, Any]],
    val_ratio: float,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    samples = list(samples)
    rng = random.Random(seed)
    rng.shuffle(samples)

    val_size = max(1, int(len(samples) * val_ratio))
    val_samples = samples[:val_size]
    train_samples = samples[val_size:]
    return train_samples, val_samples


def build_hf_datasets(
    train_samples: list[dict[str, Any]],
    val_samples: list[dict[str, Any]],
) -> tuple[Dataset, Dataset]:
    return Dataset.from_list(train_samples), Dataset.from_list(val_samples)


def tokenize_sft_example(example: dict, tokenizer, max_length: int, use_cot: bool = False) -> dict:
    prompt_text = build_training_prompt_text(
        tokenizer=tokenizer,
        dialog_1=example["dialog_1"],
        dialog_2=example["dialog_2"],
        use_cot=use_cot,
    )
    verdict = example["verdict"].strip()

    if verdict not in VERDICT_LABELS:
        raise ValueError(f"Invalid verdict: {verdict}")

    prompt_ids = tokenizer(
        prompt_text,
        add_special_tokens=False,
        truncation=False,
        padding=False,
    )["input_ids"]

    verdict_ids = tokenizer(
        verdict,
        add_special_tokens=False,
        truncation=False,
        padding=False,
    )["input_ids"]

    if len(verdict_ids) == 0:
        raise ValueError(f"Verdict tokenized to empty sequence: {verdict}")

    # optional: supervise eos too
    eos_ids = [tokenizer.eos_token_id] if tokenizer.eos_token_id is not None else []

    target_ids = verdict_ids + eos_ids

    if len(target_ids) >= max_length:
        raise ValueError(
            f"Target too long for max_length: len(target_ids)={len(target_ids)}, max_length={max_length}"
        )

    max_prompt_len = max_length - len(target_ids)
    prompt_ids = prompt_ids[:max_prompt_len]

    input_ids = prompt_ids + target_ids
    attention_mask = [1] * len(input_ids)
    labels = [-100] * len(prompt_ids) + target_ids.copy()

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }