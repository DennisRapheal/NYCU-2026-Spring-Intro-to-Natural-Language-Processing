import torch
import torch.nn as nn

class Basic_Block(nn.Module):
    def __init__(self, input_size, hidden_size):
        super(Basic_Block, self).__init__()
        self.hidden_size = hidden_size
        
        # 4 gates: input gate, forget gate, candidate cell state, output gate
        self.x2h = nn.Linear(input_size, 4 * hidden_size)
        self.h2h = nn.Linear(hidden_size, 4 * hidden_size)

    def forward(self, x, states):
        # states 包含前一個時間步的 (h_prev, c_prev)
        h_prev, c_prev = states
        gates = self.x2h(x) + self.h2h(h_prev)
        i_gate, f_gate, g_gate, o_gate = gates.chunk(4, 1)
        
        i_gate = torch.sigmoid(i_gate) # 輸入門
        f_gate = torch.sigmoid(f_gate) # 遺忘門
        g_gate = torch.tanh(g_gate)    # 候選細胞狀態
        o_gate = torch.sigmoid(o_gate) # 輸出門
        
        c_next = f_gate * c_prev + i_gate * g_gate
        h_next = o_gate * torch.tanh(c_next)
        
        return h_next, c_next

class LSTM_Model(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_size, num_classes=12, num_layers=2, bidirectional=True, weights_matrix=None):
        super(LSTM_Model, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        
        # 1. Embedding 層：將單字轉為向量
        if weights_matrix is not None:
            self.embedding = nn.Embedding.from_pretrained(weights_matrix, freeze=True)
        else:
            # 保持隨機初始化
            self.embedding = nn.Embedding(vocab_size, embed_dim)

        # 2. 建立每一層的 Basic_Blocks
        # 如果是雙向，每一層需要 forward 和 backward 兩個 block
        self.layers = nn.ModuleList()
        for i in range(num_layers):
            input_dim = embed_dim if i == 0 else hidden_size * (2 if bidirectional else 1)
            
            # 正向 Block
            layer_group = nn.ModuleDict({'fwd': Basic_Block(input_dim, hidden_size)})
            
            # 反向 Block
            if bidirectional:
                layer_group['bwd'] = Basic_Block(input_dim, hidden_size)
            
            self.layers.append(layer_group)


        fc_input_dim = hidden_size * 2 if bidirectional else hidden_size
        self.classifier = nn.Linear(fc_input_dim, num_classes)

    def forward(self, x):

        batch_size, seq_len = x.size()
        out = self.embedding(x)

        for i in range(self.num_layers):
            h_f = torch.zeros(batch_size, self.hidden_size).to(x.device)
            c_f = torch.zeros(batch_size, self.hidden_size).to(x.device)
            
            forward_outputs = []

            for t in range(seq_len):
                h_f, c_f = self.layers[i]['fwd'](out[:, t, :], (h_f, c_f))
                forward_outputs.append(h_f.unsqueeze(1))
            
            layer_out = torch.cat(forward_outputs, dim=1)

            if self.bidirectional:
                h_b = torch.zeros(batch_size, self.hidden_size).to(x.device)
                c_b = torch.zeros(batch_size, self.hidden_size).to(x.device)
                backward_outputs = []

                for t in reversed(range(seq_len)):
                    h_b, c_b = self.layers[i]['bwd'](out[:, t, :], (h_b, c_b))
                    backward_outputs.append(h_b.unsqueeze(1))
                backward_outputs.reverse()
                layer_out_b = torch.cat(backward_outputs, dim=1)
                layer_out = torch.cat([layer_out, layer_out_b], dim=-1)
            
            out = layer_out

        final_feature = out[:, -1, :] 
        logits = self.classifier(final_feature)
        return logits


class Residual_LSTM_Model(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_size, num_classes=12, num_layers=2, bidirectional=True, weights_matrix=None):
        super(Residual_LSTM_Model, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        
        # 1. Embedding 層
        if weights_matrix is not None:
            self.embedding = nn.Embedding.from_pretrained(weights_matrix, freeze=True)
        else:
            self.embedding = nn.Embedding(vocab_size, embed_dim)

        self.layers = nn.ModuleList()

        self.ln_layers = nn.ModuleList()
        self.residual_projections = nn.ModuleList() 

        for i in range(num_layers):
            input_dim = embed_dim if i == 0 else hidden_size * (2 if bidirectional else 1)
            output_dim = hidden_size * (2 if bidirectional else 1)
            
            # 建立 LSTM Block
            layer_group = nn.ModuleDict({'fwd': Basic_Block(input_dim, hidden_size)})
            if bidirectional:
                layer_group['bwd'] = Basic_Block(input_dim, hidden_size)
            self.layers.append(layer_group)

            # 建立 LayerNorm
            self.ln_layers.append(nn.LayerNorm(output_dim))

            # 如果輸入維度 != 輸出維度，建立一個線性層來對齊殘差（通常是第一層需要）
            if input_dim != output_dim:
                self.residual_projections.append(nn.Linear(input_dim, output_dim))
            else:
                self.residual_projections.append(nn.Identity()) # 維度相同則不做事

        self.classifier = nn.Linear(hidden_size * 2 if bidirectional else hidden_size, num_classes)

    def forward(self, x):
        batch_size, seq_len = x.size()
        out = self.embedding(x) 

        for i in range(self.num_layers):
            residual = out ### 新增：保存殘差路徑 ###
            
            # --- 原有的 LSTM 計算邏輯 ---
            h_f = torch.zeros(batch_size, self.hidden_size).to(x.device)
            c_f = torch.zeros(batch_size, self.hidden_size).to(x.device)
            forward_outputs = []
            for t in range(seq_len):
                h_f, c_f = self.layers[i]['fwd'](out[:, t, :], (h_f, c_f))
                forward_outputs.append(h_f.unsqueeze(1))
            layer_out = torch.cat(forward_outputs, dim=1)

            if self.bidirectional:
                h_b = torch.zeros(batch_size, self.hidden_size).to(x.device)
                c_b = torch.zeros(batch_size, self.hidden_size).to(x.device)
                backward_outputs = []
                for t in reversed(range(seq_len)):
                    h_b, c_b = self.layers[i]['bwd'](out[:, t, :], (h_b, c_b))
                    backward_outputs.append(h_b.unsqueeze(1))
                backward_outputs.reverse()
                layer_out = torch.cat([layer_out, torch.cat(backward_outputs, dim=1)], dim=-1)
            
            # --- 新增：殘差連接與 Normalization ---
            # 1. 讓 residual 維度與 layer_out 一致
            residual = self.residual_projections[i](residual)
            
            # 2. Add (殘差相加)
            out = layer_out + residual 
            
            # 3. Norm (層歸一化)
            out = self.ln_layers[i](out)

        final_feature = out[:, -1, :] 
        logits = self.classifier(final_feature)
        return logits