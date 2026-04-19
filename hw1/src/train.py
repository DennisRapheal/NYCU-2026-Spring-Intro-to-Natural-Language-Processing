import argparse
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
import torch.optim.lr_scheduler as lr_scheduler
from tqdm import tqdm
import numpy as np
import logging
import os

# 匯入自定義模組
from model.lstm import LSTM_Model, Residual_LSTM_Model
from model.transformer import SimpleTransformerModel
from model.tokenizer import TweetTokenizer, build_basic_vocab
from utils import load_data, build_glove_matrix, target_columns
from evaluate import validate
from dataset import get_train_loader, get_val_loader

def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    train_loss = 0
    all_preds = []
    all_targets = []
    
    for texts, labels in tqdm(loader, desc="Training"):
        texts, labels = texts.to(device), labels.to(device)
        
        optimizer.zero_grad()
        logits = model(texts)
        loss = criterion(logits, labels)
        
        loss.backward()
        optimizer.step()
        
        train_loss += loss.item()
        
        # 多標籤預測：Logits > 0 視為類別 1 (Sigmoid 臨界點 0.5)
        preds = (torch.sigmoid(logits) > 0.5).int()
        all_preds.append(preds.cpu().numpy())
        all_targets.append(labels.cpu().numpy())
        
    avg_loss = train_loss / len(loader)
    all_preds = np.vstack(all_preds)
    all_targets = np.vstack(all_targets)
    
    # 計算 Macro-F1 (報告第一題的核心指標)
    macro_f1 = f1_score(all_targets, all_preds, average='macro', zero_division=0)
    
    return avg_loss, macro_f1

def parse_args():
    parser = argparse.ArgumentParser(description="INLP HW1 Training Script")
    
    # --- 路徑相關 ---
    parser.add_argument("--train_path", type=str, default='../HW1_dataset/train.json')
    parser.add_argument("--val_path", type=str, default='../HW1_dataset/val.json')
    parser.add_argument("--glove_path", type=str, default='../glove.6B.100d.txt')
    
    # --- 模型超參數 ---
    parser.add_argument("--model_name", type=str, default='LSTM', choices=['LSTM', 'Residual_LSTM', 'Transformer'])
    parser.add_argument("--mode", type=str, default='basic', choices=['basic', 'transformer', 'Glove'])
    parser.add_argument("--embed_dim", type=int, default=100)
    parser.add_argument("--hidden_size", type=int, default=128)
    parser.add_argument("--num_layers", type=int, default=2)
    parser.add_argument("--bidirectional", action="store_true", default=True)
    
    # --- 訓練參數 ---
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--max_len", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    
    return parser.parse_args()

def main(args):
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_df = load_data(args.train_path)
    val_df = load_data(args.val_path)
    
    # 2. 建立 Tokenizer 與 Vocab [cite: 111]
    # 僅使用 train_df 建立 vocab
    vocab = build_basic_vocab(train_df['tweet'], min_freq=2)
    tokenizer = TweetTokenizer(mode=args.mode, vocab=vocab, max_len=args.max_len)
    
    # 3. 處理 Embedding 矩陣 
    weights_matrix = None
    if args.mode in ["basic", "Glove"]:
        vocab_size = len(vocab)
        if args.mode == "Glove":
            weights_matrix = build_glove_matrix(vocab, args.glove_path, args.embed_dim)
    else:
        vocab_size = tokenizer.tokenizer.vocab_size

    if args.model_name == "LSTM":
        model = LSTM_Model(
            vocab_size=vocab_size, 
            embed_dim=args.embed_dim, 
            hidden_size=args.hidden_size, 
            num_classes=12,
            weights_matrix=weights_matrix,
            num_layers=args.num_layers,
            bidirectional=args.bidirectional
        )
        model.to(device)
    elif args.model_name == "Residual_LSTM":
        model = Residual_LSTM_Model(
            vocab_size=vocab_size, 
            embed_dim=args.embed_dim, 
            hidden_size=args.hidden_size, 
            num_classes=12,
            weights_matrix=weights_matrix,
            num_layers=args.num_layers,
            bidirectional=args.bidirectional
        )
        model.to(device)
    elif args.model_name == "Transformer":
        model = SimpleTransformerModel(
            vocab_size=vocab_size, 
            embed_dim=args.embed_dim, 
            hidden_size=args.hidden_size, 
            num_classes=12,
            num_layers=args.num_layers,
            nhead=4,
            dropout=0.1,
            weights_matrix=weights_matrix
        )
        model.to(device)
    else:
        raise ValueError(f"Unsupported model name: {args.model_name}")

    pos_counts = torch.tensor(train_df[target_columns].sum().values, dtype=torch.float)
    pos_weights = (len(train_df) - pos_counts) / pos_counts
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weights.to(device)) 

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=10, min_lr=1e-7)
    
    train_loader = get_train_loader(train_df, tokenizer, batch_size=args.batch_size, max_len=args.max_len)
    val_loader = get_val_loader(val_df, tokenizer, batch_size=args.batch_size, max_len=args.max_len)
    
    os.makedirs(f"../ckpt/{args.model_name}", exist_ok=True)
    log_filename = f"../ckpt/{args.model_name}/{args.mode}_l{args.num_layers}.log"
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s | %(message)s',
        handlers=[
            logging.FileHandler(log_filename),
            logging.StreamHandler()
        ]
    )
    
    best_f1 = 0
    unfreeze_epoch = int(args.epochs * 0.8)
    for epoch in range(args.epochs):
        if epoch == unfreeze_epoch and args.mode == "Glove":
            print("--- Unfreezing Embedding Layer for Fine-tuning ---")
            for param in model.embedding.parameters():
                param.requires_grad = True
            
        t_loss, t_f1 = train_one_epoch(model, train_loader, optimizer, criterion, device)
        v_loss, v_f1 = validate(model, val_loader, criterion, device)

        scheduler.step(v_loss)
        current_lr = optimizer.param_groups[0]['lr']
        
        log_content = (f"Epoch {epoch+1:02d} | LR: {current_lr:.6f} | "
               f"Train Loss: {t_loss:.4f}, F1: {t_f1:.4f} | "
               f"Val Loss: {v_loss:.4f}, F1: {v_f1:.4f}")

        logging.info(log_content)
        
        if v_f1 > best_f1:
            best_f1 = v_f1
            torch.save(model.state_dict(), f"../ckpt/{args.model_name}/best_{args.mode}_model_l{args.num_layers}.pth")
            print(f"Best model saved with F1: {best_f1:.4f}")

if __name__ == "__main__":
    args = parse_args()
    main(args)