import torch
import torch.nn as nn
from Tool import AA_LIST

# 2. LSTM模型定义，用于从氨基酸序列提取蛋白质特征
class ProteinSeqLSTM(nn.Module):
    def __init__(self, embedding_dim=10, hidden_dim=32, output_dim=64,
                 num_layers=1, bidirectional=True, dropout=0.3,sequence_tensor=None):
        super().__init__()
        # 将序列批量编码成固定长度的索引张量 (4283, max_len)
        self.seq_tensor = sequence_tensor

        # 定义嵌入层，将氨基酸索引映射为嵌入向量
        self.embedding = nn.Embedding(num_embeddings=len(AA_LIST) + 1, embedding_dim=embedding_dim,
                                      padding_idx=0)  # +1 因为索引从1开始，0是padding

        # 定义LSTM层，batch第一维，支持多层和双向
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=dropout if num_layers > 1 else 0.0
        )

        direction_factor = 2 if bidirectional else 1

        # 定义简单的全连接层实现注意力权重计算（对时间步加权）
        self.attn_fc = nn.Linear(hidden_dim * direction_factor, 1)

        # 定义最终输出线性层将LSTM输出维度映射到输出维度
        self.fc = nn.Linear(hidden_dim * direction_factor, output_dim)

    def forward(self, arguments):
        embedding1, embedding2, X = arguments

        x = self.embedding(self.seq_tensor)  # 嵌入层编码氨基酸索引，shape [batch_size, seq_len, embedding_dim]

        out, _ = self.lstm(x)  # LSTM计算序列特征，shape [batch_size, seq_len, hidden_dim*方向数]

        attn_weights = torch.softmax(self.attn_fc(out), dim=1)  # 计算时间步注意力权重，shape [batch_size, seq_len, 1]

        attn_output = torch.sum(out * attn_weights, dim=1)  # 权重加权求和得到序列表示，shape [batch_size, hidden_dim*方向数]

        final_feat = self.fc(attn_output)  # 经过全连接映射，shape [batch_size, output_dim]

        return embedding1, embedding2, final_feat, X
