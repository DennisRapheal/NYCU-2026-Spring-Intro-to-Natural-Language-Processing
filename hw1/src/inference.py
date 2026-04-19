import argparse
import os

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoTokenizer

from dataset import get_test_loader
from utils import load_data
from finetune_bert import build_model


TARGET_COLS = [
    "ineffective",
    "unnecessary",
    "pharma",
    "rushed",
    "side-effect",
    "mandatory",
    "country",
    "ingredients",
    "political",
    "none",
    "conspiracy",
    "religious",
]


def inference_bert(model, loader, device):
    model.eval()
    all_preds = []
    all_ids = []

    with torch.no_grad():
        for batch in tqdm(loader, desc="Inference"):
            input_ids, ids = batch

            input_ids = input_ids.to(device)
            attention_mask = (input_ids != 0).long().to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits

            preds = (torch.sigmoid(logits) > 0.5).int().cpu().numpy()

            all_preds.append(preds)
            all_ids.extend(list(ids))

    all_preds = np.vstack(all_preds)
    return all_ids, all_preds


def save_predictions(ids, preds, output_csv):
    df = pd.DataFrame(preds, columns=TARGET_COLS)
    df.insert(0, "index", ids)

    os.makedirs(os.path.dirname(output_csv) or ".", exist_ok=True)
    df.to_csv(output_csv, index=False)
    print(f"Saved prediction csv to: {output_csv}")


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--test_path", type=str, default="../HW1_dataset/test.json")
    parser.add_argument("--ckpt_path", type=str, default="../ckpt/BERT/best_model.pth")
    parser.add_argument(
        "--model_name",
        type=str,
        default="digitalepidemiologylab/covid-twitter-bert-v2",
    )
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--max_len", type=int, default=64)
    parser.add_argument("--lora_r", type=int, default=8)
    parser.add_argument("--lora_alpha", type=int, default=16)
    parser.add_argument("--output_csv", type=str, default="../pred.csv")

    return parser.parse_args()


def main():
    args = parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)

    test_df = load_data(args.test_path)
    test_loader = get_test_loader(
        test_df,
        tokenizer,
        batch_size=args.batch_size,
        max_len=args.max_len,
        mode="BERT",
    )

    model = build_model(
        model_name=args.model_name,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        device=device,
    )

    state_dict = torch.load(args.ckpt_path, map_location=device)
    model.load_state_dict(state_dict, strict=False)
    print(f"Loaded checkpoint from: {args.ckpt_path}")

    ids, preds = inference_bert(model, test_loader, device)
    save_predictions(ids, preds, args.output_csv)


if __name__ == "__main__":
    main()