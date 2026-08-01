import torch
import torch.nn as nn
import torch.nn.functional as F
from Tool import net_args

class FusionLayer(nn.Module):

    def __init__(self, dimension, dropout, GNNlayers):
        super().__init__()
        self.GNNlayers = GNNlayers
        self.fullConnectionLayer = nn.Sequential(
            nn.Linear(dimension * 2, dimension),  # 第一个线性层，输入维度是 dimension * 2，输出维度是 dimension
            nn.BatchNorm1d(dimension),  # 对第一个线性层的输出进行批归一化
            nn.Softmax(dim=1),  # 将第一个批归一化的输出转换为概率分布
            nn.Dropout(dropout),  # 应用dropout以减少过拟合
            nn.Linear(dimension, int(dimension / 2)),  # 第二个线性层，输出维度减半
            nn.BatchNorm1d(int(dimension / 2)),  # 对第二个线性层的输出进行批归一化
            nn.Softmax(dim=1),  # 将第二个批归一化的输出转换为概率分布

            nn.Linear(int(dimension / 2), 1),  # 第三个线性层，输出维度为1，通常用于回归或二分类的最后一层
            nn.BatchNorm1d(1),  # 尝试对单个输出进行批归一化
            nn.Sigmoid()  # 将输出压缩到(0, 1)区间，通常用于二分类的输出
        )

        # 添加映射到统一维度（与 embedding2 维度一致）
        self.embed_project = nn.ModuleList([
            nn.Linear(net_args.kgDimension, net_args.ddiDimension),     # for embedding1
            nn.Identity(),                                               # embedding2 不变
            nn.Linear(net_args.SequenceDimension, net_args.ddiDimension),  # for embedding3
            nn.Linear(net_args.GoDimension, net_args.ddiDimension)      # for embedding4
        ])

        # 多头注意力层
        self.multihead_attn = nn.MultiheadAttention(embed_dim=net_args.ddiDimension, num_heads=4, batch_first=True)

        # 注意力输出后 flatten + 融合降维
        self.post_attn_fc = nn.Linear(4 * net_args.ddiDimension, dimension)


        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, arguments):
        if self.GNNlayers == 1:
            embedding1, X = arguments
            Embedding = embedding1
        elif self.GNNlayers == 2:
            embedding1, embedding2, X = arguments
            Embedding = torch.cat([embedding1, embedding2], 1)
        elif self.GNNlayers == 3:
            embedding1, embedding2, embedding3, X = arguments

            embedding1_att = self.embed_project[0](embedding1)
            proj_emb2 = self.embed_project[1](embedding2)
            embedding3_att = self.embed_project[2](embedding3)

            batch_size = net_args.ProteinNumber

            # 计算与基准embedding2的点积权重（绝对值）
            att1 = torch.abs(torch.einsum('ij,ij->i', embedding1_att, proj_emb2)).view(batch_size, 1)
            att3 = torch.abs(torch.einsum('ij,ij->i', embedding3_att, proj_emb2)).view(batch_size, 1)

            # 拼接权重，归一化
            att = torch.cat([att1, att3], dim=1)  # (batch_size, 3)
            att_score = F.softmax(att, dim=1)  # 归一化到三者和为1

            # 加权对应embedding
            embedding1_weighted = embedding1 * att_score[:, 0].unsqueeze(1)
            embedding3_weighted = embedding3 * att_score[:, 1].unsqueeze(1)

            # 直接拼接基准embedding2，不加权
            Embedding = torch.cat([embedding1_weighted, proj_emb2, embedding3_weighted], dim=1)

        elif self.GNNlayers == 4:
            embedding1, embedding2, embedding3, embedding4, X = arguments
            # Embedding = torch.cat([embedding1, embedding2, embedding3, embedding4], 1)
            embedding1_att = self.embed_project[0](embedding1)
            proj_emb2 = self.embed_project[1](embedding2)
            embedding3_att = self.embed_project[2](embedding3)
            embedding4_att = self.embed_project[3](embedding4)

            batch_size = net_args.ProteinNumber

            # 计算与基准embedding2的点积权重（绝对值）
            att1 = torch.abs(torch.einsum('ij,ij->i', embedding1_att, proj_emb2)).view(batch_size, 1)
            att3 = torch.abs(torch.einsum('ij,ij->i', embedding3_att, proj_emb2)).view(batch_size, 1)
            att4 = torch.abs(torch.einsum('ij,ij->i', embedding4_att, proj_emb2)).view(batch_size, 1)

            # 拼接权重，归一化
            att = torch.cat([att1, att3, att4], dim=1)  # (batch_size, 3)
            att_score = F.softmax(att, dim=1)  # 归一化到三者和为1

            # 加权对应embedding
            embedding1_weighted = embedding1 * att_score[:, 0].unsqueeze(1)
            embedding3_weighted = embedding3 * att_score[:, 1].unsqueeze(1)
            embedding4_weighted = embedding4 * att_score[:, 2].unsqueeze(1)

            # 直接拼接基准embedding2，不加权
            Embedding = torch.cat([embedding1_weighted, proj_emb2, embedding3_weighted, embedding4_weighted], dim=1)

            # # 统一维度映射
            # proj_emb1 = self.embed_project[0](embedding1)
            # proj_emb2 = self.embed_project[1](embedding2)
            # proj_emb3 = self.embed_project[2](embedding3)
            # proj_emb4 = self.embed_project[3](embedding4)
            #
            # # 堆叠为 (batch_size, 4, dim)
            # tokens = torch.stack([proj_emb1, proj_emb2, proj_emb3, proj_emb4], dim=1)
            #
            # # 多头注意力
            # attn_output, attn_weights = self.multihead_attn(tokens, tokens, tokens)  # Q=K=V
            #
            # # 拼接多头输出 (batch, 4*dim) → 融合为 (batch, dim)
            # Embedding = attn_output.reshape(net_args.ProteinNumber, -1)
            # Embedding = self.post_attn_fc(attn_output_flat)



        X = X.long()
        drugA = X[:, 0]
        drugB = X[:, 1]
        finalEmbedding = torch.cat([Embedding[drugA], Embedding[drugB]], 1).float()
        return self.fullConnectionLayer(finalEmbedding)
