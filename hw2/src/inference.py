from __future__ import annotations

import argparse
import csv
import json
import os

import torch
from peft import PeftModel
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from model.config import load_config
from model.prompts import build_inference_prompt_text, normalize_prediction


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
def predict_batch(
    tokenizer,
    model,
    samples: list[dict],
    max_length: int,
    use_cot: bool = False,
) -> list[str]:
    prompts = [
        build_inference_prompt_text(
            tokenizer=tokenizer,
            dialog_1=sample["dialog_1"],
            dialog_2=sample["dialog_2"],
            use_cot=use_cot,
        )
        for sample in samples
    ]

    inputs = tokenizer(
        prompts,
        return_tensors="pt",
        truncation=True,
        max_length=max_length,
        padding=True,
    )

    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    input_seq_len = inputs["input_ids"].shape[1]

    outputs = model.generate(
        **inputs,
        max_new_tokens=128 if use_cot else 4,
        do_sample=False,
        temperature=0.0,
        top_p=1.0,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )

    preds: list[str] = []
    for i in range(outputs.shape[0]):
        generated = outputs[i][input_seq_len:]
        pred_text = tokenizer.decode(generated, skip_special_tokens=True).strip()
        pred = normalize_prediction(pred_text)
        if pred == "INVALID":
            pred = "tie"
        preds.append(pred)

    return preds


def run_inference(
    tokenizer,
    model,
    samples: list[dict],
    max_length: int,
    batch_size: int,
    use_cot: bool = False,
) -> list[dict]:
    results: list[dict] = []

    for start in tqdm(range(0, len(samples), batch_size), desc="Inferencing", leave=True):
        batch_samples = samples[start:start + batch_size]
        batch_preds = predict_batch(
            tokenizer=tokenizer,
            model=model,
            samples=batch_samples,
            max_length=max_length,
            use_cot=use_cot,
        )

        for idx, (sample, pred) in enumerate(zip(batch_samples, batch_preds), start=start):
            sample_id = sample.get("id", idx + 1)
            results.append(
                {
                    "id": sample_id,
                    "verdict": pred,
                }
            )

    return results


def save_submission_csv(rows: list[dict], output_path: str) -> None:
    with open(output_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "verdict"])
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run inference for HW2 submission.")
    parser.add_argument("--config", type=str, required=True, help="Path to config YAML.")
    parser.add_argument(
        "--adapter_path",
        type=str,
        required=True,
        help="Path to the saved LoRA adapter directory.",
    )
    parser.add_argument(
        "--test_data",
        type=str,
        default="HW2_dataset/test.json",
        help="Path to test json file.",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=4,
        help="Batch size for inference.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    with open(args.test_data, "r", encoding="utf-8") as f:
        test_samples = json.load(f)

    tokenizer, model = load_eval_model(
        base_model_name=cfg.model_name,
        adapter_path=args.adapter_path,
    )

    predictions = run_inference(
        tokenizer=tokenizer,
        model=model,
        samples=test_samples,
        max_length=cfg.max_length,
        batch_size=args.batch_size,
        use_cot=cfg.use_cot,
    )

    os.makedirs(cfg.output_dir, exist_ok=True)
    output_path = os.path.join(cfg.output_dir, "submission.csv")
    save_submission_csv(predictions, output_path)

    print(f"Saved submission to: {output_path}")


if __name__ == "__main__":
    main()