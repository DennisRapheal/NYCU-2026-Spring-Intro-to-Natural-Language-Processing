# case_study_bert.py
import argparse
import os
import random
from typing import List, Tuple, Dict

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer

from utils import load_data
from finetune_bert import build_model, build_base_model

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


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def clean_tokens(tokens: List[str]) -> List[str]:
    return [t.replace("\n", " ") for t in tokens]


def select_samples(
    df: pd.DataFrame,
    num_samples: int,
    seed: int,
    sample_ids: List[int] = None,
    target_label: str = None,
) -> pd.DataFrame:
    if sample_ids:
        sample_ids = set(sample_ids)
        if "index" in df.columns:
            picked = df[df["index"].isin(sample_ids)].copy()
        elif "ID" in df.columns:
            picked = df[df["ID"].isin(sample_ids)].copy()
        else:
            raise ValueError("Cannot find `index` or `ID` column in dataframe.")
        return picked.head(num_samples)

    if target_label is not None:
        if target_label not in df.columns:
            raise ValueError(f"target_label={target_label} not found in dataframe columns.")
        subset = df[df[target_label] == 1].copy()
        if len(subset) == 0:
            raise ValueError(f"No positive samples found for label `{target_label}`.")
        return subset.sample(min(num_samples, len(subset)), random_state=seed)

    return df.sample(min(num_samples, len(df)), random_state=seed)


def row_id(row: pd.Series):
    if "index" in row:
        return row["index"]
    if "ID" in row:
        return row["ID"]
    return row.name


def get_text(row: pd.Series) -> str:
    if "tweet" in row:
        return row["tweet"]
    raise ValueError("Cannot find `tweet` column in dataframe.")


def get_ground_truth_labels(row: pd.Series) -> List[str]:
    labels = []
    for col in TARGET_COLS:
        if col in row and int(row[col]) == 1:
            labels.append(col)
    return labels


def encode_text(tokenizer, text: str, max_len: int, device):
    enc = tokenizer(
        text,
        truncation=True,
        padding="max_length",
        max_length=max_len,
        return_tensors="pt",
    )
    return {k: v.to(device) for k, v in enc.items()}


from transformers import AutoModelForSequenceClassification
from peft import LoraConfig, get_peft_model, TaskType


def build_base_model_for_case_study(model_name, device):
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=12,
        problem_type="multi_label_classification",
        attn_implementation="eager",
    )
    model.to(device)
    model.eval()
    return model


def build_lora_model_for_case_study(model_name, lora_r, lora_alpha, device):
    base_model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=12,
        problem_type="multi_label_classification",
        attn_implementation="eager",
    )

    peft_config = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=lora_r,
        lora_alpha=lora_alpha,
        target_modules="all-linear",
        lora_dropout=0.1,
    )

    model = get_peft_model(base_model, peft_config)
    model.to(device)
    model.eval()
    return model


def load_before_model(args, device):
    if args.before_mode == "base":
        model = build_base_model_for_case_study(args.model_name, device)
        if args.stage1_ckpt_path:
            state_dict = torch.load(args.stage1_ckpt_path, map_location=device)
            model.load_state_dict(state_dict, strict=False)

    elif args.before_mode == "stage1":
        if not args.stage1_ckpt_path:
            raise ValueError("--stage1_ckpt_path is required when before_mode=stage1")
        model = build_base_model_for_case_study(args.model_name, device)
        state_dict = torch.load(args.stage1_ckpt_path, map_location=device)
        model.load_state_dict(state_dict, strict=False)

    else:
        raise ValueError(f"Unknown before_mode: {args.before_mode}")

    model.eval()
    return model


def load_after_model(args, device):
    model = build_lora_model_for_case_study(
        model_name=args.model_name,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        device=device,
    )
    state_dict = torch.load(args.stage2_ckpt_path, map_location=device)
    model.load_state_dict(state_dict, strict=False)
    model.eval()
    return model


@torch.no_grad()
def forward_with_attn(model, enc):
    outputs = model(
        input_ids=enc["input_ids"],
        attention_mask=enc["attention_mask"],
        output_attentions=True,
    )
    logits = outputs.logits[0].detach().cpu()
    probs = torch.sigmoid(logits)
    attentions = outputs.attentions
    return logits, probs, attentions


def pick_target_label(
    row: pd.Series,
    probs_after: torch.Tensor,
    force_label: str = None,
) -> Tuple[int, str]:
    if force_label is not None:
        return TARGET_COLS.index(force_label), force_label

    gt_labels = get_ground_truth_labels(row)
    if len(gt_labels) > 0:
        gt_indices = [TARGET_COLS.index(x) for x in gt_labels]
        best_idx = max(gt_indices, key=lambda i: float(probs_after[i]))
        return best_idx, TARGET_COLS[best_idx]

    best_idx = int(torch.argmax(probs_after).item())
    return best_idx, TARGET_COLS[best_idx]


def topk_probs(probs: torch.Tensor, k: int = 5) -> List[Tuple[str, float]]:
    values, indices = torch.topk(probs, k=min(k, len(TARGET_COLS)))
    return [(TARGET_COLS[int(i)], float(v)) for v, i in zip(values, indices)]


def get_valid_token_positions(input_ids, attention_mask, tokenizer):
    ids = input_ids[0].tolist()
    mask = attention_mask[0].tolist()
    tokens = tokenizer.convert_ids_to_tokens(ids)

    valid = []
    for i, (tok, m) in enumerate(zip(tokens, mask)):
        if m == 0:
            continue
        if tok in {tokenizer.cls_token, tokenizer.sep_token, tokenizer.pad_token}:
            continue
        valid.append(i)
    return tokens, valid


def cls_attention_scores(attentions, valid_positions):
    # attentions[-1]: [B, heads, seq, seq]
    last = attentions[-1][0]                # [heads, seq, seq]
    mean_attn = last.mean(dim=0)            # [seq, seq]
    cls_to_all = mean_attn[0]               # [seq]
    scores = {pos: float(cls_to_all[pos].item()) for pos in valid_positions}
    return scores


def leave_one_out_scores(model, enc, target_idx: int, tokenizer, valid_positions):
    input_ids = enc["input_ids"].clone()
    attention_mask = enc["attention_mask"]

    with torch.no_grad():
        base_logits = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
        ).logits[0]
    base_score = float(base_logits[target_idx].item())

    if tokenizer.mask_token_id is not None:
        replacement_id = tokenizer.mask_token_id
    elif tokenizer.unk_token_id is not None:
        replacement_id = tokenizer.unk_token_id
    else:
        raise ValueError("Tokenizer has neither mask_token_id nor unk_token_id.")

    scores = {}
    for pos in valid_positions:
        masked_ids = input_ids.clone()
        masked_ids[0, pos] = replacement_id
        with torch.no_grad():
            masked_logits = model(
                input_ids=masked_ids,
                attention_mask=attention_mask,
            ).logits[0]
        masked_score = float(masked_logits[target_idx].item())
        scores[pos] = base_score - masked_score
    return base_score, scores


def top_tokens(tokens, score_dict: Dict[int, float], k: int = 8):
    ranked = sorted(score_dict.items(), key=lambda x: x[1], reverse=True)[:k]
    return [(tokens[pos], pos, score) for pos, score in ranked]


def format_label_list(items: List[Tuple[str, float]]) -> str:
    return ", ".join([f"{label} ({score:.3f})" for label, score in items])


def format_token_list(items: List[Tuple[str, int, float]]) -> str:
    return ", ".join([f"{tok} [pos={pos}, score={score:.4f}]" for tok, pos, score in items])


def analyze_one_example(before_model, after_model, tokenizer, row, args, device):
    text = get_text(row)
    enc = encode_text(tokenizer, text, args.max_len, device)

    tokens, valid_positions = get_valid_token_positions(
        enc["input_ids"], enc["attention_mask"], tokenizer
    )
    tokens = clean_tokens(tokens)

    logits_before, probs_before, attn_before = forward_with_attn(before_model, enc)
    logits_after, probs_after, attn_after = forward_with_attn(after_model, enc)

    target_idx, target_label = pick_target_label(row, probs_after, args.analysis_label)

    attn_scores_before = cls_attention_scores(attn_before, valid_positions)
    attn_scores_after = cls_attention_scores(attn_after, valid_positions)

    base_logit_before, loo_before = leave_one_out_scores(
        before_model, enc, target_idx, tokenizer, valid_positions
    )
    base_logit_after, loo_after = leave_one_out_scores(
        after_model, enc, target_idx, tokenizer, valid_positions
    )

    result = {
        "id": row_id(row),
        "tweet": text,
        "ground_truth": get_ground_truth_labels(row),
        "target_label": target_label,
        "before_top_labels": topk_probs(probs_before, k=args.top_k_labels),
        "after_top_labels": topk_probs(probs_after, k=args.top_k_labels),
        "before_target_prob": float(probs_before[target_idx].item()),
        "after_target_prob": float(probs_after[target_idx].item()),
        "before_target_logit": float(base_logit_before),
        "after_target_logit": float(base_logit_after),
        "before_top_attention_tokens": top_tokens(tokens, attn_scores_before, k=args.top_k_tokens),
        "after_top_attention_tokens": top_tokens(tokens, attn_scores_after, k=args.top_k_tokens),
        "before_top_important_tokens": top_tokens(tokens, loo_before, k=args.top_k_tokens),
        "after_top_important_tokens": top_tokens(tokens, loo_after, k=args.top_k_tokens),
    }
    return result


def write_markdown(results, output_path, args):
    lines = []
    lines.append("# BERT Case Study\n")
    lines.append(f"- before_mode: `{args.before_mode}`")
    lines.append(f"- model_name: `{args.model_name}`")
    lines.append(f"- stage2_ckpt_path: `{args.stage2_ckpt_path}`")
    if args.stage1_ckpt_path:
        lines.append(f"- stage1_ckpt_path: `{args.stage1_ckpt_path}`")
    lines.append("")

    if args.before_mode == "base" and not args.stage1_ckpt_path:
        lines.append("> Warning: `before_mode=base` compares against a model without task-specific tuning. "
                     "For a fairer before/after comparison, `before_mode=stage1` is usually better.\n")

    for i, r in enumerate(results, 1):
        lines.append(f"## Example {i} (ID = {r['id']})")
        lines.append("")
        lines.append(f"**Tweet**: {r['tweet']}")
        lines.append("")
        lines.append(f"**Ground Truth Labels**: {', '.join(r['ground_truth']) if r['ground_truth'] else 'None'}")
        lines.append("")
        lines.append(f"**Chosen Analysis Label**: `{r['target_label']}`")
        lines.append("")
        lines.append(f"**Before Top Labels**: {format_label_list(r['before_top_labels'])}")
        lines.append("")
        lines.append(f"**After Top Labels**: {format_label_list(r['after_top_labels'])}")
        lines.append("")
        lines.append(
            f"**Target `{r['target_label']}` prob**: "
            f"before = {r['before_target_prob']:.4f}, after = {r['after_target_prob']:.4f}"
        )
        lines.append("")
        lines.append("### Top Attention Tokens")
        lines.append("")
        lines.append(f"- Before: {format_token_list(r['before_top_attention_tokens'])}")
        lines.append(f"- After:  {format_token_list(r['after_top_attention_tokens'])}")
        lines.append("")
        lines.append("### Top Leave-One-Out Important Tokens")
        lines.append("")
        lines.append(f"- Before: {format_token_list(r['before_top_important_tokens'])}")
        lines.append(f"- After:  {format_token_list(r['after_top_important_tokens'])}")
        lines.append("")
        lines.append("### Short Interpretation")
        lines.append("")
        lines.append(
            "- You can describe whether finetuning shifts the model from generic COVID-related words "
            "to label-specific trigger phrases."
        )
        lines.append(
            "- For the report, prioritize the leave-one-out tokens as the main evidence, "
            "and use attention tokens as supporting evidence."
        )
        lines.append("")

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def parse_args():
    parser = argparse.ArgumentParser(description="Case study for BERT before/after finetuning")

    parser.add_argument("--train_path", type=str, default="../HW1_dataset/train.json")
    parser.add_argument(
        "--model_name",
        type=str,
        default="digitalepidemiologylab/covid-twitter-bert-v2",
    )

    parser.add_argument("--before_mode", type=str, default="stage1", choices=["stage1", "base"])
    parser.add_argument("--stage1_ckpt_path", type=str, default="../ckpt/BERT/best_stage1_classifier.pth")
    parser.add_argument("--stage2_ckpt_path", type=str, default="../ckpt/BERT/best_model.pth")

    parser.add_argument("--lora_r", type=int, default=8)
    parser.add_argument("--lora_alpha", type=int, default=16)
    parser.add_argument("--max_len", type=int, default=64)

    parser.add_argument("--num_samples", type=int, default=3)
    parser.add_argument("--sample_ids", type=int, nargs="*", default=None)
    parser.add_argument("--label", type=str, default=None)
    parser.add_argument("--analysis_label", type=str, default=None)

    parser.add_argument("--top_k_tokens", type=int, default=8)
    parser.add_argument("--top_k_labels", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--output_md", type=str, default="case_study.md")
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)

    device = get_device()
    print(f"Using device: {device}")

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    df = load_data(args.train_path)

    samples = select_samples(
        df=df,
        num_samples=args.num_samples,
        seed=args.seed,
        sample_ids=args.sample_ids,
        target_label=args.label,
    )

    before_model = load_before_model(args, device)
    after_model = load_after_model(args, device)

    results = []
    for _, row in samples.iterrows():
        result = analyze_one_example(
            before_model=before_model,
            after_model=after_model,
            tokenizer=tokenizer,
            row=row,
            args=args,
            device=device,
        )
        results.append(result)

    os.makedirs(os.path.dirname(args.output_md) or ".", exist_ok=True)
    write_markdown(results, args.output_md, args)
    print(f"Saved case study markdown to: {args.output_md}")


if __name__ == "__main__":
    main()