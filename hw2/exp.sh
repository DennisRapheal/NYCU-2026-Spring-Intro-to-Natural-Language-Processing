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
  --config configs/qlora_sft_qwen3B_multi_b8.yaml \
  --project inlp-hw2-judge \
  --name qlora-sft-qwen3b-4gpu_b8 \
  --group qlora-sft

CUDA_VISIBLE_DEVICES=0,5,6,7 \
accelerate launch \
  --multi_gpu \
  --num_processes 4 \
  --num_machines 1 \
  --mixed_precision fp16 \
  --machine_rank 0 \
  --main_process_ip 127.0.0.1 \
  --main_process_port 29507 \
  src/train.py \
  --config configs/qlora_sft_qwen3B_multi_b16.yaml \
  --project inlp-hw2-judge \
  --name qlora-sft-qwen3b-4gpu_b16_nocot \
  --group qlora-sft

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
  --config configs/qlora_sft_qwen3B_multi_b32.yaml \
  --project inlp-hw2-judge \
  --name qlora-sft-qwen3b-4gpu_b32 \
  --group qlora-sft