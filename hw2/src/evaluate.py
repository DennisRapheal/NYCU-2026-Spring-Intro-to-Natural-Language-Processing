from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from model.config import load_config
# from model.prompts import build_sft_prompt, build_sft_cot_prompt, normalize_prediction
from model.prompts import build_inference_prompt_text, normalize_prediction
from model.data import split_train_val
from tqdm import tqdm
import os


def load_eval_model(base_model_name: str, adapter_path: str):
    tokenizer = AutoTokenizer.from_pretrained(adapter_path, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )

    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        quantization_config=quantization_config,
        device_map="auto",
    )
    model = PeftModel.from_pretrained(base_model, adapter_path)
    model.eval()
    return tokenizer, model


@torch.no_grad()
def predict_one(tokenizer, model, sample: dict, max_length: int, use_cot: bool = False) -> str:
    prompt = build_inference_prompt_text(
        tokenizer=tokenizer,
        dialog_1=sample["dialog_1"],
        dialog_2=sample["dialog_2"],
        use_cot=use_cot,
    )

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=max_length,
    )

    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    outputs = model.generate(
        **inputs,
        max_new_tokens=256 if use_cot else 4,
        do_sample=False,
        temperature=0.0,
        top_p=1.0,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )

    generated = outputs[0][inputs["input_ids"].shape[1]:]
    pred_text = tokenizer.decode(generated, skip_special_tokens=True).strip()
    return normalize_prediction(pred_text)


def evaluate_split(tokenizer, model, samples: list[dict], max_length: int, use_cot: bool = False) -> dict:
    total = 0
    correct = 0
    pred_counter = Counter()
    gold_counter = Counter()
    confusion = defaultdict(Counter)

    pbar = tqdm(samples, desc="Evaluating", leave=True)

    for sample in pbar:
        gold = sample["verdict"]
        pred = predict_one(tokenizer, model, sample, max_length, use_cot=use_cot)

        total += 1
        gold_counter[gold] += 1
        pred_counter[pred] += 1
        confusion[gold][pred] += 1

        if pred == gold:
            correct += 1

        current_acc = correct / total if total > 0 else 0.0
        pbar.set_postfix(acc=f"{current_acc:.4f}")

    accuracy = correct / total if total > 0 else 0.0

    per_label_accuracy = {}
    for label, count in gold_counter.items():
        per_label_accuracy[label] = confusion[label][label] / count if count > 0 else 0.0

    return {
        "total": total,
        "correct": correct,
        "accuracy": accuracy,
        "pred_distribution": dict(pred_counter),
        "gold_distribution": dict(gold_counter),
        "per_label_accuracy": per_label_accuracy,
        "confusion": {k: dict(v) for k, v in confusion.items()},
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a QLoRA SFT checkpoint.")
    parser.add_argument("--config", type=str, required=True, help="Path to config YAML.")
    parser.add_argument(
        "--adapter_path",
        type=str,
        required=True,
        help="Path to the saved LoRA adapter directory.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    with open(cfg.train_path, "r", encoding="utf-8") as f:
        samples = json.load(f)

    _, val_samples = split_train_val(
        samples=samples,
        val_ratio=cfg.val_ratio,
        seed=cfg.seed,
    )

    tokenizer, model = load_eval_model(
        base_model_name=cfg.model_name,
        adapter_path=args.adapter_path,
    )

    metrics = evaluate_split(
        tokenizer=tokenizer,
        model=model,
        samples=val_samples,
        max_length=cfg.max_length,
        use_cot=cfg.use_cot,
    )

    folder = cfg.output_dir
    output_path = os.path.join(folder, "eval_metrics.json")

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    print(f"Saved evaluation metrics to: {output_path}")


if __name__ == "__main__":
    main()