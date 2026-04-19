import torch
import torch.nn as nn
import math

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=512):
        super(PositionalEncoding, self).__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]

class SimpleTransformerModel(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_size, num_classes=12, num_layers=2, nhead=4, dropout=0.1, weights_matrix=None):
        super(SimpleTransformerModel, self).__init__()
        
        if weights_matrix is not None:
            self.embedding = nn.Embedding.from_pretrained(weights_matrix, freeze=True)
        else:
            self.embedding = nn.Embedding(vocab_size, embed_dim)
        
        # Transformer 需要輸入維度等於 d_model，如果 embed_dim != hidden_size 則需轉換
        self.embedding_projection = nn.Linear(embed_dim, hidden_size) if embed_dim != hidden_size else nn.Identity()
        
        # 2. 位置編碼
        self.pos_encoder = PositionalEncoding(hidden_size)
        
        # 3. Transformer Encoder Layers
        # 我們將 dim_feedforward 設為 hidden_size * 2 或 4 (與 LSTM 參數量對齊)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_size, 
            nhead=nhead, 
            dim_feedforward=hidden_size * 2, 
            dropout=dropout,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # 4. 分類器
        self.classifier = nn.Linear(hidden_size, num_classes)
        # self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x: [batch_size, seq_len]
        
        # Embedding & Projection
        out = self.embedding(x)
        out = self.embedding_projection(out)
        
        # Add Positional Encoding
        out = self.pos_encoder(out)
        
        # Transformer Encoder
        # out: [batch_size, seq_len, hidden_size]
        out = self.transformer_encoder(out)
        
        # Pooling: 取序列的平均值作為特徵，這在短文本分類中通常比取最後一個 token 穩定
        final_feature = out.mean(dim=1) 
        logits = self.classifier(final_feature)
        return logits