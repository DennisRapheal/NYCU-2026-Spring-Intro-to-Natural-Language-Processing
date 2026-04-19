# Kaggle Link
https://www.kaggle.com/competitions/2026-inlp-hw-2
join the competition, set up legacy api key and download dataset

kaggle competitions download -c 2026-inlp-hw-2

mkdir HW2_dataset
mv 2026-inlp-hw-2.zip HW2_dataset/
cd HW2_dataset
unzip 2026-inlp-hw-2.zip

# Project
repo/
├─ src/
│  ├─ model/
│  │  ├─ config.py
│  │  ├─ prompts.py
│  │  ├─ data.py
│  │  ├─ llama_loader.py
│  │  └─ sft_trainer.py
│  ├─ train.py
│  └─ evaluate.py
├─ configs/
│  └─ qlora_sft.yaml
├─ outputs/
├─ requirements.txt
└─ README.md

# Case
{
    "dialog_1": [
      {
        "content": "Can you explain to me what breadth first search is?",
        "role": "user"
      },
      {
        "content": "Certainly! Breadth First Search (BFS) is a graph traversal algorithm that starts traversing the graph from the root node and explores all the neighboring nodes at the present depth level before moving on to the nodes at the next depth level. In other words, it explores all the nodes at the current level before moving on to the nodes at the next level. \n\nBFS uses a queue data structure for traversal, which ensures that the nodes are visited in a breadth-first manner. The algorithm keeps track of the visited nodes to avoid revisiting them, and it also keeps track of the parent node of each visited node to reconstruct the shortest path from the root node to any other node in the graph.\n\nBFS is commonly used in pathfinding and finding the shortest path between two nodes in an unweighted graph. It is also used in other applications such as web crawlers, social network analysis, and more.",
        "role": "assistant"
      }
    ],
    "dialog_2": [
      {
        "content": "Can you explain to me what breadth first search is?",
        "role": "user"
      },
      {
        "content": "Breadth first search (BFS) is an algorithm for traversing a graph. It starts at a given node and explores all of the node's neighboring nodes before moving on to any other nodes. This process continues until all of the nodes in the graph have been visited.\n\nBFS is a relatively simple algorithm, but it can be very efficient for graphs with a large number of nodes. This is because BFS only needs to keep track of the nodes that it has already visited, which can be a much smaller set than the entire graph.\n\nBFS can be used for a variety of tasks, such as finding the shortest path between two nodes in a graph, or finding all of the nodes that are connected to a given node.\n\nHere is an example of how BFS can be used to find the shortest path between two nodes in a graph:\n\n1. Start at the first node.\n2. Add the first node to the queue.\n3. While the queue is not empty:\n    * Remove the first node from the queue.\n    * For each neighbor of the removed node:\n        * If the neighbor has not been visited:\n            * Add the neighbor to the queue.\n            * Mark the neighbor as visited.\n\nThe first node in the queue will always be the node that is closest to the starting node. The nodes that are added to the queue later will be the nodes that are further away from the starting node.\n\nHere is an example of how BFS can be used to find all of the nodes that are connected to a given node:\n\n1. Start at the given node.\n2. Add the given node to the queue.\n3. While the queue is not empty:\n    * Remove the first node from the queue.\n    * For each neighbor of the removed node:\n        * If the neighbor has not been visited:\n            * Add the neighbor to the queue.\n            * Mark the neighbor as visited.\n\nAll of the nodes that are added to the queue will be the nodes that are connected to the given node.",
        "role": "assistant"
      }
    ],
    "num_turns": 1,
    "verdict": "A",
    "id": 2
  },


# ignore "num_turns" when training,

# Set up Env
conda create -n nlp_hw2 python=3.10 -y
conda activate nlp_hw2
pip install --force-reinstall --no-cache-dir torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt

# Authentication for llama modle



# Training
CUDA_VISIBLE_DEVICES=7 python src/train.py --config configs/qlora_sft_llama3B.yaml
CUDA_VISIBLE_DEVICES=5 python src/train.py --config configs/qlora_sft_qwen3B.yaml

CUDA_VISIBLE_DEVICES=1,2,3,4 \
accelerate launch \
  --multi_gpu \
  --num_processes 4 \
  --num_machines 1 \
  --mixed_precision fp16 \
  --machine_rank 0 \
  --main_process_ip 127.0.0.1 \
  --main_process_port 29505 \
  src/train.py \
  --config configs/qlora_sft_qwen3B_multi_b16.yaml \
  --project inlp-hw2-judge \
  --name qlora-sft-qwen3b-4gpu-b16-v3-ep6 \
  --group qlora-sft

# Evaluation
python src/evaluate.py \
  --config configs/qlora_sft_llama3B.yaml \
  --adapter_path outputs/llama32_3b_qlora_sft_cot_cccc

CUDA_VISIBLE_DEVICES= python src/evaluate.py \
  --config configs/qlora_sft_qwen3B_multi_b16.yaml \
  --adapter_path outputs/qwen25_3b_qlora_sft_batch16_v3/checkpoint-675

# Inference
CUDA_VISIBLE_DEVICES=5 python src/inference.py \
  --config configs/qlora_sft_qwen3B_multi_b16.yaml \
  --adapter_path outputs/qwen25_3b_qlora_sft_batch16_v3/checkpoint-675
  --test_data HW2_dataset/test.json \
  --batch_size 8

# 匯出包含所有詳細相依項的 yaml
conda env export > environment.yml