import argparse
import os
import random
import logging

import numpy as np
import torch
import torch.nn as nn
from evaluate import validate_bert
from sklearn.metrics import f1_score
from tqdm import tqdm
import torch.optim.lr_scheduler as lr_scheduler
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup,
    DebertaV2Tokenizer
)
from peft import LoraConfig, get_peft_model, TaskType

from utils import *
from dataset import get_train_loader, get_val_loader


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_model(model_name, lora_r, lora_alpha, device):
    base_model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=12,
        problem_type="multi_label_classification",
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
    return model


def build_base_model(model_name, device):
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=12,
        problem_type="multi_label_classification",
    )
    model.to(device)
    return model


def add_lora(model, lora_r, lora_alpha):
    peft_config = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=lora_r,
        lora_alpha=lora_alpha,
        target_modules="all-linear",
        lora_dropout=0.1,
    )
    model = get_peft_model(model, peft_config)
    return model


def train_one_epoch(model, loader, optimizer, scheduler, criterion, device):
    model.train()
    train_loss = 0.0
    all_preds = []
    all_targets = []

    for batch in tqdm(loader, desc="Training"):
        input_ids, attention_mask, labels = batch

        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device)
        labels = labels.to(device).float()

        optimizer.zero_grad()


        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.logits

        loss = criterion(logits, labels)
        loss.backward()

        optimizer.step()
        scheduler.step()

        train_loss += loss.item()

        preds = (torch.sigmoid(logits) > 0.5).int()
        all_preds.append(preds.cpu().numpy())
        all_targets.append(labels.cpu().int().cpu().numpy())

    avg_loss = train_loss / len(loader)
    all_preds = np.vstack(all_preds)
    all_targets = np.vstack(all_targets)
    macro_f1 = f1_score(all_targets, all_preds, average="macro", zero_division=0)
    # scheduler.step()

    return avg_loss, macro_f1


def parse_args():
    parser = argparse.ArgumentParser(description="INLP HW1 Training Script")

    parser.add_argument("--train_path", type=str, default="../HW1_dataset/train.json")
    parser.add_argument("--val_path", type=str, default="../HW1_dataset/val.json")

    parser.add_argument("--stage1_epochs", type=int, default=20)
    parser.add_argument("--stage2_epochs", type=int, default=30)
    parser.add_argument("--stage1_lr", type=float, default=1e-3)
    parser.add_argument("--stage2_lr", type=float, default=1e-4)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--max_len", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--model_name", type=str, default="BERT")
    parser.add_argument("--lora_r", type=int, default=8)
    parser.add_argument("--lora_alpha", type=int, default=16)

    return parser.parse_args()


def main(args):
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_df = load_data(args.train_path)
    val_df = load_data(args.val_path)

    pretrained_name = "digitalepidemiologylab/covid-twitter-bert-v2"
    tokenizer = AutoTokenizer.from_pretrained(pretrained_name)

    train_loader = get_train_loader(
        train_df, tokenizer, batch_size=args.batch_size, max_len=args.max_len, mode="BERT"
    )
    val_loader = get_val_loader(
        val_df, tokenizer, batch_size=args.batch_size, max_len=args.max_len, mode="BERT"
    )

    pos_counts = torch.tensor(train_df[target_columns].sum().values, dtype=torch.float)
    pos_weights = (len(train_df) - pos_counts) / torch.clamp(pos_counts, min=1.0)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weights.to(device))

    ckpt_dir = os.path.join("../ckpt", args.model_name)
    os.makedirs(ckpt_dir, exist_ok=True)

    log_filename = os.path.join(ckpt_dir, "finetune.log")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(message)s",
        handlers=[
            logging.FileHandler(log_filename),
            logging.StreamHandler(),
        ],
    )

    # ----------------------
    # Stage 1: classifier only
    # ----------------------
    logging.info("===== Stage 1: Train classifier only =====")
    model = build_base_model(pretrained_name, device)
    unfreeze_classifier_only(model)

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.stage1_lr,
        weight_decay=0.01,
    )

    total_steps = len(train_loader) * args.stage1_epochs

    # scheduler = lr_scheduler.CosineAnnealingLR(
    #     optimizer,
    #     T_max=args.stage1_epochs,
    #     eta_min=1e-6,
    # )
    
    scheduler = lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=args.stage1_lr,
        epochs=args.stage1_epochs,
        steps_per_epoch=len(train_loader),
        pct_start=0.1,
        anneal_strategy="cos"
    )
    
    best_f1_stage1 = 0.0
    for epoch in range(args.stage1_epochs):
        t_loss, t_f1 = train_one_epoch(
            model, train_loader, optimizer, scheduler, criterion, device
        )
        v_loss, v_f1 = validate_bert(model, val_loader, criterion, device)

        current_lr = optimizer.param_groups[0]["lr"]
        logging.info(
            f"[Stage 1] Epoch {epoch + 1:02d} | LR: {current_lr:.6f} | "
            f"Train Loss: {t_loss:.4f}, F1: {t_f1:.4f} | "
            f"Val Loss: {v_loss:.4f}, F1: {v_f1:.4f}"
        )

        if v_f1 > best_f1_stage1:
            best_f1_stage1 = v_f1
            save_path = os.path.join(ckpt_dir, "best_stage1_classifier.pth")
            torch.save(model.state_dict(), save_path)
            print(f"Stage 1 best model saved to {save_path} with F1: {best_f1_stage1:.4f}")

    # load best stage1
    stage1_path = os.path.join(ckpt_dir, "best_stage1_classifier.pth")
    model.load_state_dict(torch.load(stage1_path, map_location=device))

    # ----------------------
    # Stage 2: add LoRA
    # ----------------------
    logging.info("===== Stage 2: Train LoRA + classifier =====")
    model = add_lora(model, args.lora_r, args.lora_alpha)
    model.to(device)
    unfreeze_lora_and_classifier(model)
    model.print_trainable_parameters()

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.stage2_lr,
        weight_decay=0.01,
    )

    total_steps = len(train_loader) * args.stage2_epochs
    # scheduler = get_linear_schedule_with_warmup(
    #     optimizer,
    #     num_warmup_steps=int(0.1 * total_steps),
    #     num_training_steps=total_steps,
    # )
    scheduler = lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=args.stage2_lr,
        epochs=args.stage2_epochs,
        steps_per_epoch=len(train_loader),
        pct_start=0.1,
        anneal_strategy="cos"
    )

    best_f1_stage2 = 0.0
    for epoch in range(args.stage2_epochs):
        t_loss, t_f1 = train_one_epoch(
            model, train_loader, optimizer, scheduler, criterion, device
        )
        v_loss, v_f1 = validate_bert(model, val_loader, criterion, device)

        current_lr = optimizer.param_groups[0]["lr"]
        logging.info(
            f"[Stage 2] Epoch {epoch + 1:02d} | LR: {current_lr:.6f} | "
            f"Train Loss: {t_loss:.4f}, F1: {t_f1:.4f} | "
            f"Val Loss: {v_loss:.4f}, F1: {v_f1:.4f}"
        )

        if v_f1 > best_f1_stage2:
            best_f1_stage2 = v_f1
            save_path = os.path.join(ckpt_dir, "best_model.pth")
            torch.save(model.state_dict(), save_path)
            print(f"Stage 2 best model saved to {save_path} with F1: {best_f1_stage2:.4f}")


if __name__ == "__main__":
    args = parse_args()
    main(args)