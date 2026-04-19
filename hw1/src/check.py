import json
import pandas as pd
import numpy as np


dataset_dir = '../HW1_dataset/'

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
        # 提取 ID 與 Tweet 內容 [cite: 36, 38]
        entry = {
            'ID': item['ID'],
            'tweet': item['tweet']
        }
        
        # 初始化所有標籤為 0 
        for col in target_columns:
            entry[col] = 0
            
        # 根據 labels 欄位將對應的標籤設為 1 [cite: 40, 41]
        # 注意：labels 是一個字典，key 是標籤名稱
        if 'labels' in item:
            for label_name in item['labels'].keys():
                if label_name in target_columns:
                    entry[label_name] = 1
                    
        processed_data.append(entry)
    
    return pd.DataFrame(processed_data)

# 2. 執行讀取
train_df = load_data(dataset_dir + 'train.json')

# 查看前幾筆結果
print(f"訓練集數量: {len(train_df)}")
print(train_df[['ID', 'tweet'] + target_columns[:3]].head())

# 3. 檢查類別分佈 (用於報告第 1 題：資料不均分析) 
label_counts = train_df[target_columns].sum().sort_values(ascending=False)
print("\n各類別樣本數量:")
print(label_counts)