CUDA_VISIBLE_DEVICES=6 python train.py --model_name Transformer --mode Glove --embed_dim 100 --glove_path glove.6B.100d.txt --epochs 100 --num_layers 1 --hidden_size 128 --batch_size 256
CUDA_VISIBLE_DEVICES=6 python train.py --model_name Transformer --mode basic --embed_dim 100 --epochs 100 --num_layers 1 --hidden_size 128 --batch_size 256

CUDA_VISIBLE_DEVICES=6 python train.py --model_name Residual_LSTM --mode Glove --embed_dim 100 --glove_path glove.6B.100d.txt --epochs 100 --num_layers 1 --hidden_size 128 --batch_size 256
CUDA_VISIBLE_DEVICES=6 python train.py --model_name Residual_LSTM --mode Glove --embed_dim 100 --glove_path glove.6B.100d.txt --epochs 100 --num_layers 5 --hidden_size 128 --batch_size 256

CUDA_VISIBLE_DEVICES=6 python train.py --model_name LSTM --mode Glove --embed_dim 100 --glove_path glove.6B.100d.txt --epochs 100 --num_layers 1 --hidden_size 128 --batch_size 256
CUDA_VISIBLE_DEVICES=6 python train.py --model_name LSTM --mode Glove --embed_dim 100 --glove_path glove.6B.100d.txt --epochs 100 --num_layers 5 --hidden_size 128 --batch_size 256

# CUDA_VISIBLE_DEVICES=6 python train.py --model_name Transformer --mode Glove --embed_dim 100 --glove_path glove.6B.100d.txt --epochs 100 --num_layers 5 --hidden_size 128 --batch_size 256
# CUDA_VISIBLE_DEVICES=6 python train.py --model_name Transformer --mode basic --embed_dim 100 --epochs 100 --num_layers 5 --hidden_size 128 --batch_size 256

# CUDA_VISIBLE_DEVICES=6 python train.py --model_name Transformer --mode Glove --embed_dim 100 --glove_path glove.6B.100d.txt --epochs 150 --num_layers 10 --hidden_size 128 --batch_size 256
# CUDA_VISIBLE_DEVICES=6 python train.py --model_name Transformer --mode basic --embed_dim 100 --epochs 100 --num_layers 10 --hidden_size 128 --batch_size 256


# scp dennis@192.168.46.152:/home/dennis/repos/2026nlp/hw1/pred.csv downloads/nlphw1_pred.csv