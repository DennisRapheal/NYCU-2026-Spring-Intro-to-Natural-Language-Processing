import json
import pandas as pd
import numpy as np
import torch

target_columns = [
    'ineffective', 'unnecessary', 'pharma', 'rushed', 'side-effect', 
    'mandatory', 'country', 'ingredients', 'political', 'none', 
    'conspiracy', 'religious'
]

def load_data(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    processed_data = []
    
    for item in data:
        entry = {
            'ID': item['ID'],
            'tweet': item['tweet']
        }
        
        for col in target_columns:
            entry[col] = 0

        if 'labels' in item:
            for label_name in item['labels'].keys():
                if label_name in target_columns:
                    entry[label_name] = 1
                    
        processed_data.append(entry)
    
    return pd.DataFrame(processed_data)


def build_glove_matrix(vocab, glove_path, embed_dim=100):
    matrix = torch.randn(len(vocab), embed_dim)
    found_count = 0
    with open(glove_path, 'r', encoding='utf-8') as f:
        for line in f:
            values = line.split()
            word = values[0]
            if word in vocab:
                idx = vocab[word]

                vector = np.array(values[1:], dtype='float32')
                matrix[idx] = torch.from_numpy(vector)
                found_count += 1
    
    print(f"在 GloVe 中找到了 {found_count}/{len(vocab)} 個單字")
    return matrix


def freeze_all(model):
    for param in model.parameters():
        param.requires_grad = False


def unfreeze_classifier_only(model):
    freeze_all(model)
    for name, param in model.named_parameters():
        if "classifier" in name or "score" in name:
            param.requires_grad = True


def unfreeze_lora_and_classifier(model):
    for name, param in model.named_parameters():
        if "lora_" in name or "classifier" in name or "score" in name:
            param.requires_grad = True
        else:
            param.requires_grad = False