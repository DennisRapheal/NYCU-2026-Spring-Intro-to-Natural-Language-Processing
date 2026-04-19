from transformers import AutoTokenizer
import json
import numpy as np

# 載入 Llama 3.1 Tokenizer
tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B-Instruct")

lengths = []
path = "/home/dennis/repos/2026nlp/hw2/HW2_dataset/train.json"

def format_dialog(dialog):
    """模擬將對話轉換為純文字"""
    return "\n".join([f"{m['role']}: {m['content']}" for m in dialog])

with open(path, "r") as f:
    data = json.load(f)
    for item in data:
        # 根據你的資料結構，模型輸入通常會包含這兩個對話
        # 我們模擬最常見的組合方式
        full_text = (
            f"Dialog 1:\n{format_dialog(item['dialog_1'])}\n\n"
            f"Dialog 2:\n{format_dialog(item['dialog_2'])}\n\n"
            f"Verdict: {item['verdict']}" # 加上答案部分，這在訓練時也會佔用長度
        )
        
        # 使用 tokenizer 計算 token 數量
        tokens = tokenizer.encode(full_text)
        lengths.append(len(tokens))

# 顯示統計結果
print(f"--- 統計結果 ---")
print(f"總資料筆數: {len(lengths)}")
print(f"最大長度: {max(lengths)}")
print(f"最小長度: {min(lengths)}")
print(f"平均長度: {sum(lengths)/len(lengths):.2f}")
print(f"中位數長度: {np.median(lengths)}")

# 針對 2080 Ti 的顯存邊界進行分析
print(f"\n--- 顯存壓力評估 ---")
for threshold in [512, 1024, 1280, 1536, 2048]:
    count = sum(1 for l in lengths if l > threshold)
    percentage = (count / len(lengths)) * 100
    print(f"超過 {threshold:4d} tokens 的比例: {percentage:6.2f}%")