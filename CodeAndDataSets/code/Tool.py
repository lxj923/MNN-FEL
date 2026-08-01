import pandas as pd
import numpy as np
import random
import argparse
import warnings
import torch

warnings.simplefilter(action="ignore", category=pd.errors.SettingWithCopyWarning)

parser = argparse.ArgumentParser(description='模型参数设置')

parser.add_argument('--weight_decay', type=float, default=1e-4, choices=[3e-4], help="weight_decay")  # 权重衰减
parser.add_argument('--lr', type=float, default=5 * 1e-4, choices=[5e-4], help="learning rate")  # 学习率
parser.add_argument('--epoch', type=int, default=40, choices=[40], help="epochs_number")  # 整个训练数据集被用于更新模型权重的次数
parser.add_argument('--batch_size', type=int, default=8192, choices=[8192], help="batch_size")  # 模型在一次梯度更新中所处理的样本数量
parser.add_argument('--kgDimension', type=int, default=32, choices=[64], help="7kDimension")  # PAN特征维度
parser.add_argument('--ddiDimension', type=int, default=512, choices=[512], help="ddiDimension")  # PPI特征维度
parser.add_argument('--sample_number', type=int, default=90, choices=[7], help="sample_number")  # 每个节点上采样的邻居数量
parser.add_argument('--dropout', type=float, default=0.3, choices=[0.3], help="dropout")  # Dropout率（即神经元被丢弃的概率）
parser.add_argument('--pLayers', type=int, default=1, choices=[1], help="pLayers")  # 图神经网络中的传播层数
parser.add_argument('--n_splits', type=int, default=5, choices=[5], help="n_splits")  # 指定了数据集被分割成多少个子集
parser.add_argument('--SequenceDimension', type=int, default=64, choices=[512], help="SequenceDimension")
parser.add_argument('--GoDimension', type=int, default=64, choices=[512], help="GoDimension")
parser.add_argument('--ProteinNumber', type=int, default=4283, choices=[512], help="ProteinNumber")
net_args = parser.parse_args()


# 1. 氨基酸字典（22种）及对应索引映射
AA_LIST = "ACDEFGHIKLMNPQRSTUVWY"
# 创建字典，将每个氨基酸字符映射到唯一的索引，方便后续编码
AA_TO_IDX = {aa: i + 1 for i, aa in enumerate(AA_LIST)}


def sequence_to_index(seq, max_len=512):
    """
    将单个氨基酸序列转换成索引列表，同时进行固定长度处理：
    - 若序列长度小于max_len，则后面补0（padding索引）
    - 若序列长度超过max_len，则截断到max_len长度

    参数：
        seq (str): 氨基酸序列字符串
        max_len (int): 设定序列的最大长度，统一padding或截断

    返回：
        List[int]: 对应的氨基酸索引列表，长度为max_len
    """
    idx_seq = [AA_TO_IDX.get(aa, 0) for aa in seq]  # 未知氨基酸默认映射到0
    if len(idx_seq) < max_len:
        idx_seq += [0] * (max_len - len(idx_seq))  # 不足则补0
    else:
        idx_seq = idx_seq[:max_len]  # 超长则截断
    return idx_seq


def batch_sequences_to_tensor(sequences, max_len=512):
    """
    将批量氨基酸序列转换成统一长度的索引tensor，方便模型输入。

    参数：
        sequences (List[str]): 多个氨基酸序列列表
        max_len (int): 统一序列长度

    返回：
        torch.LongTensor: 大小为 (batch_size, max_len) 的索引张量
    """
    idx_seqs = [sequence_to_index(seq, max_len) for seq in sequences]
    return torch.tensor(idx_seqs, dtype=torch.long).to('cuda')


def data_preprocessing(data):
    protein_number = pd.read_csv("../dataset/ProteinNumber.csv")
    key_list = list(protein_number.iloc[:, 0])  # 取第0列所有行，没有列索引的标号
    value_list = list(protein_number.iloc[:, 1])

    protein_map = dict(zip(key_list, value_list))

    entitymap = {}
    entitylist = np.array(data.iloc[:, 1]).tolist()  # 实体的名称列表
    for entity in entitylist:
        if entity not in entitymap:
            entitymap[entity] = len(entitymap)

    relationmap = {}
    relationlist = np.array(data.iloc[:, 2]).tolist()
    for relation in relationlist:
        if relation not in relationmap:
            relationmap[relation] = len(relationmap)

    data.iloc[:, 0] = data.iloc[:, 0].map(protein_map)
    data.iloc[:, 1] = data.iloc[:, 1].map(entitymap)
    data.iloc[:, 2] = data.iloc[:, 2].map(relationmap)

    return data


def NegativeGenerate(KG, PPIlist):
    NegativeSamplelist = []
    NegativeSampleCounter = 0
    while NegativeSampleCounter < len(PPIlist):
        PPInumber1 = random.randint(0, KG['0'].nunique() - 1)
        PPInumber2 = random.randint(0, KG['0'].nunique() - 1)
        if PPInumber1 == PPInumber2:
            continue
        PPIpair = []
        PPIpair.append(PPInumber1)
        PPIpair.append(PPInumber2)
        flag = 0
        for pair in PPIlist:
            if PPIpair == pair:
                flag = 1
                break
        if flag == 1:
            continue
        for pair in NegativeSamplelist:
            if PPIpair == pair:
                flag = 1
                break
        if flag == 1:
            continue
        if flag == 0:
            NegativeSamplelist.append(PPIpair)
            NegativeSampleCounter = NegativeSampleCounter + 1
            print(f'NegativeGenerate:{len(PPIlist) - NegativeSampleCounter}')
    return pd.DataFrame(NegativeSamplelist)


def GO_preprocessing(data):
    # # 分成三类：BP、MF、CC
    df_bp = data[data['GO_Category'] == 'BP'].copy()
    df_mf = data[data['GO_Category'] == 'MF'].copy()
    df_cc = data[data['GO_Category'] == 'CC'].copy()

    df_bp = df_bp.iloc[:, :3]
    df_mf = df_mf.iloc[:, :3]
    df_cc = df_cc.iloc[:, :3]

    df_bp = data_preprocessing(df_bp)
    df_bp = torch.tensor(df_bp.to_numpy().astype(int)).to('cuda')

    df_mf = data_preprocessing(df_mf)
    df_mf = torch.tensor(df_mf.to_numpy().astype(int)).to('cuda')

    df_cc = data_preprocessing(df_cc)
    df_cc = torch.tensor(df_cc.to_numpy().astype(int)).to('cuda')

    return df_bp, df_mf, df_cc


# def sequence_to_onehot(seq, max_len=512):
#     """
#     将单个氨基酸序列转换为 one-hot 编码，并固定长度为 max_len
#     """
#     onehot = torch.zeros((max_len, 22))  # 初始化为全 0
#     for i in range(min(len(seq), max_len)):
#         aa = seq[i]
#         if aa in AA_TO_IDX:
#             onehot[i][AA_TO_IDX[aa]] = 1.0  # 对应位置置为 1
#     return onehot
#
#
# def batch_sequences_to_onehot_tensor(sequences, max_len=512):
#     """
#     批量转换氨基酸序列为 one-hot 编码张量
#     返回: (batch_size, max_len, 20)
#     """
#     tensor_list = [sequence_to_onehot(seq, max_len) for seq in sequences]
#     return torch.stack(tensor_list).to('cuda')
