import numpy as np
import torch
from sklearn.metrics import f1_score
from tqdm import tqdm

# def validate_bert(model, loader, criterion, device):
#     model.eval()
#     val_loss = 0.0
#     all_preds = []
#     all_targets = []

#     with torch.no_grad():
#         for batch in tqdm(loader, desc="Validation"):
#             input_ids, labels = batch

#             input_ids = input_ids.to(device)
#             labels = labels.to(device).float()

#             attention_mask = (input_ids != 0).long().to(device)

#             outputs = model(input_ids=input_ids, attention_mask=attention_mask)
#             logits = outputs.logits

#             loss = criterion(logits, labels)
#             val_loss += loss.item()

#             preds = (torch.sigmoid(logits) > 0.5).int()
#             all_preds.append(preds.cpu().numpy())
#             all_targets.append(labels.cpu().int().numpy())

#     avg_loss = val_loss / len(loader)
#     all_preds = np.vstack(all_preds)
#     all_targets = np.vstack(all_targets)
#     macro_f1 = f1_score(all_targets, all_preds, average="macro", zero_division=0)

#     return avg_loss, macro_f1

def validate_bert(model, loader, criterion, device):
    model.eval()
    val_loss = 0.0
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for batch in tqdm(loader, desc="Validation"):
            input_ids, attention_mask, labels = batch

            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            labels = labels.to(device).float()

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits

            loss = criterion(logits, labels)
            val_loss += loss.item()

            preds = (torch.sigmoid(logits) > 0.5).int()
            all_preds.append(preds.cpu().numpy())
            all_targets.append(labels.cpu().int().numpy())

    avg_loss = val_loss / len(loader)
    all_preds = np.vstack(all_preds)
    all_targets = np.vstack(all_targets)
    macro_f1 = f1_score(all_targets, all_preds, average="macro", zero_division=0)

    return avg_loss, macro_f1

def validate(model, loader, criterion, device):
    model.eval()
    val_loss = 0
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for texts, labels in loader:
            texts, labels = texts.to(device), labels.to(device)
            logits = model(texts)

            loss = criterion(logits, labels)
            val_loss += loss.item()
            
            preds = (torch.sigmoid(logits) > 0.5).int()
            all_preds.append(preds.cpu().numpy())
            all_targets.append(labels.cpu().numpy())
            
    avg_loss = val_loss / len(loader)
    all_preds = np.vstack(all_preds)
    all_targets = np.vstack(all_targets)
    macro_f1 = f1_score(all_targets, all_preds, average='macro', zero_division=0)
    
    return avg_loss, macro_f1