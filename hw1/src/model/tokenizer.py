import re
import torch
from collections import Counter
from transformers import AutoTokenizer
import numpy as np

class TweetTokenizer:
    def __init__(self, mode="basic", vocab=None, max_len=64):
        self.mode = mode
        self.max_len = max_len
        self.vocab = vocab
        
        if mode == "transformer":
            self.tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
    
    def tokenize(self, text):
        mode = self.mode.lower()
        if mode in ["basic", "glove"]:
            text = str(text).lower()
            text = re.sub(r"[^a-zA-Z0-9\s]", "", text) 
            return text.split()
        return None

    def encode(self, text):
        if self.mode == "transformer":
            encoding = self.tokenizer(
                text,
                padding='max_length',
                truncation=True,
                max_length=self.max_len,
                return_tensors="pt"
            )
            return encoding['input_ids'].squeeze(0)
        
        else:
            # 這裡處理 "basic" 與 "Glove" 
            tokens = self.tokenize(text)
            
            # 關鍵修正：確保 tokens 不是 None
            if tokens is None:
                tokens = [] 
                
            indexed = [self.vocab.get(t, self.vocab.get("<UNK>", 1)) for t in tokens]
            
            # Padding & Truncating [cite: 9]
            if len(indexed) < self.max_len:
                indexed += [self.vocab.get("<PAD>", 0)] * (self.max_len - len(indexed))
            else:
                indexed = indexed[:self.max_len]
            return torch.tensor(indexed, dtype=torch.long)


def build_basic_vocab(sentences, min_freq=2):
    all_words = []
    for s in sentences:
        # 統一用 basic 邏輯來建立 vocab
        text = s.lower()
        text = re.sub(r"[^a-zA-Z0-9\s]", "", text)
        all_words.extend(text.split())
    
    counts = Counter(all_words)
    vocab = {"<PAD>": 0, "<UNK>": 1}
    for word, freq in counts.items():
        if freq >= min_freq:
            vocab[word] = len(vocab)
    return vocab

