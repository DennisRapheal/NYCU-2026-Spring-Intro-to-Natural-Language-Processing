conda create -n nlp_hw1 python=3.10 -y
conda activate nlp_hw1
pip install pandas
pip install torch
pip install scikit-learn
pip install transformers
pip install peft
pip install tiktoken
pip install -U sentencepiece protobuf


python train.py --mode basic --embed_dim 100 --epochs 200 --num_layers 3 --hidden_size 128 --batch_size 256
python train.py --mode Glove --embed_dim 100 --glove_path glove.6B.100d.txt --epochs 200 --num_layers 3 --hidden_size 128 --batch_size 256

python train.py --model_name Transformer --mode Glove --embed_dim 100 --glove_path glove.6B.100d.txt --epochs 200 --num_layers 1 --hidden_size 128 --batch_size 256
python train.py --model_name Transformer --mode basic --embed_dim 100 --epochs 200 --num_layers 1 --hidden_size 128 --batch_size 256

python finetune_bert.py --epochs 200 --lr 1e-3 --batch_size 32

python inference_bert.py \
  --test_path ../HW1_dataset/test.json \
  --ckpt_path ../ckpt/BERT/best_model.pth \
  --output_csv ../pred.csv

python case_study_bert.py \
  --train_path ../HW1_dataset/train.json \
  --before_mode stage1 \
  --stage1_ckpt_path ../ckpt/BERT/best_stage1_classifier.pth \
  --stage2_ckpt_path ../ckpt/BERT/best_model.pth \
  --num_samples 3 \
  --label religious \
  --output_md ../case_study.md

mv src HW1_111550006_code
zip HW1_111550006.zip HW1_111550006_code/model/lstm.py HW1_111550006_code/model/transformer.py HW1_111550006_code/model/tokenizer.py HW1_111550006_code/train.py HW1_111550006_code/finetune_bert.py HW1_111550006_code/inference.py HW1_111550006_code/evaluate.py HW1_111550006_code/utils.py HW1_111550006_code/case_study_bert.py HW1_111550006_report.pdf
mv HW1_111550006_code src
