import pandas as pd
from torch.utils.data import Dataset, DataLoader
import torch
import re
from collections import Counter

# --- 共用分詞器 ---
def basic_tokenizer(text):
    text = str(text).lower()
    text = re.sub(r"[^a-zA-Z0-9\s]", "", text)
    return text.split()

# for LSTM and Residual_LSTM (use model/tokenizer.py)
class TweetDataset(Dataset):
    def __init__(self, df, tokenizer, max_len=64, is_test=False):
        self.df = df
        self.tokenizer = tokenizer # 這裡傳入的是 TweetTokenizer 物件
        self.max_len = max_len
        self.is_test = is_test
        # 作業要求的 12 個標籤 [cite: 66]
        self.target_cols = [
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

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        text = row['tweet']

        token_tensor = self.tokenizer.encode(text)

        if not isinstance(token_tensor, torch.Tensor):
            token_tensor = torch.tensor(token_tensor, dtype=torch.long)
        else:
            token_tensor = token_tensor.long()

        token_tensor = token_tensor[:self.max_len]

        if len(token_tensor) < self.max_len:
            pad_len = self.max_len - len(token_tensor)
            token_tensor = torch.cat(
                [token_tensor, torch.zeros(pad_len, dtype=torch.long)],
                dim=0
            )
        
        if self.is_test:
            # 測試集回傳 ID 用於 Kaggle 提交 [cite: 36, 61]
            return token_tensor, str(row['ID'])
        else:
            # 訓練與驗證集回傳標籤 [cite: 40]
            labels = row[self.target_cols].values.astype(float)
            return token_tensor, torch.tensor(labels, dtype=torch.float)


class TweetDataset4BERT(Dataset):
    def __init__(self, df, tokenizer, max_len=64, is_test=False):
        self.df = df
        self.tokenizer = tokenizer 
        self.max_len = max_len
        self.is_test = is_test
        self.target_cols = [
            "ineffective", "unnecessary", "pharma", "rushed", 
            "side-effect", "mandatory", "country", "ingredients", 
            "political", "none", "conspiracy", "religious"
        ]

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        text = str(row['tweet'])

        # 使用 Hugging Face Tokenizer 的正確姿勢
        encoding = self.tokenizer(
            text,
            add_special_tokens=True,
            max_length=self.max_len,
            padding='max_length',     # 自動補齊
            truncation=True,          # 自動截斷
            return_tensors="pt"
        )

        # encoding 包含 input_ids 和 attention_mask
        input_ids = encoding['input_ids'].flatten()
        attention_mask = encoding['attention_mask'].flatten()

        if self.is_test:
            return input_ids, attention_mask, str(row['ID'])
        else:
            labels = torch.tensor(row[self.target_cols].values.astype(float), dtype=torch.float)
            return input_ids, attention_mask, labels



# --- 封裝三個 Loader 的函式 ---

def get_train_loader(train_df, tokenizer, batch_size=32, max_len=64, mode="basic"):
    if mode == "BERT":
        dataset = TweetDataset4BERT(train_df, tokenizer, max_len=max_len, is_test=False)
    else:
        dataset = TweetDataset(train_df, tokenizer, max_len=max_len, is_test=False)
    return DataLoader(dataset, batch_size=batch_size, shuffle=True)

def get_val_loader(val_df, tokenizer, batch_size=32, max_len=64, mode="basic"):
    if mode == "BERT":
        dataset = TweetDataset4BERT(val_df, tokenizer, max_len=max_len, is_test=False)
    else:
        dataset = TweetDataset(val_df, tokenizer, max_len=max_len, is_test=False)
    return DataLoader(dataset, batch_size=batch_size, shuffle=False)

def get_test_loader(test_df, tokenizer, batch_size=32, max_len=64, mode="basic"):
    if mode == "BERT":
        dataset = TweetDataset4BERT(test_df, tokenizer, max_len=max_len, is_test=True)
    else:
        dataset = TweetDataset(test_df, tokenizer, max_len=max_len, is_test=True)
    return DataLoader(dataset, batch_size=batch_size, shuffle=False)