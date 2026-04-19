# python train.py --mode Glove --embed_dim 100 --glove_path /home/dennis/repos/2026nlp/hw1/src/glove.6B.100d.txt --epochs 200 --num_layers 3 --hidden_size 128 --batch_size 256 --lr 1e-3
# python train.py --mode basic --embed_dim 100 --epochs 200 --num_layers 3 --hidden_size 128 --batch_size 256 --lr 1e-3

# python train.py --mode Glove --embed_dim 100 --glove_path /home/dennis/repos/2026nlp/hw1/src/glove.6B.100d.txt --epochs 150 --num_layers 1 --hidden_size 128 --batch_size 256 --lr 1e-3
# python train.py --mode basic --embed_dim 100 --epochs 150 --num_layers 1 --hidden_size 128 --batch_size 256 --lr 1e-3

# python train.py --mode Glove --embed_dim 100 --glove_path /home/dennis/repos/2026nlp/hw1/src/glove.6B.100d.txt --epochs 70 --num_layers 5 --hidden_size 128 --batch_size 256 --lr 1e-3 --model_name Residual_LSTM
# python train.py --mode basic --embed_dim 100 --epochs 70 --num_layers 5 --hidden_size 128 --batch_size 256 --lr 1e-3 --model_name Residual_LSTM

# python train.py --mode Glove --embed_dim 100 --glove_path /home/dennis/repos/2026nlp/hw1/src/glove.6B.100d.txt --epochs 70 --num_layers 1 --hidden_size 128 --batch_size 256 --lr 1e-3 --model_name Residual_LSTM
# python train.py --mode basic --embed_dim 100 --epochs 70 --num_layers 1 --hidden_size 128 --batch_size 256 --lr 1e-3 --model_name Residual_LSTM

python train.py --mode Glove --embed_dim 100 --glove_path /home/dennis/repos/2026nlp/hw1/src/glove.6B.100d.txt --epochs 150 --num_layers 10 --hidden_size 128 --batch_size 256 --lr 1e-3 --model_name Residual_LSTM
python train.py --mode basic --embed_dim 100 --epochs 150 --num_layers 10 --hidden_size 128 --batch_size 256 --lr 1e-3 --model_name Residual_LSTM

CUDA_VISIBLE_DEVICES=4 python finetune_bert.py --model_name BERT3 --stage1_epochs 30 --stage2_epochs 300 --stage1_lr 1e-3 --stage2_lr 1e-4

CUDA_VISIBLE_DEVICES=3 python finetune_bert.py --model_name BERT_onecyc --stage1_epochs 50 --stage2_epochs 300 --stage1_lr 1e-3 --stage2_lr 1e-4