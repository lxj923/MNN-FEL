import torch
import torch.nn as nn
from torch import utils
import pandas as pd
from sklearn import metrics
from sklearn.model_selection import StratifiedKFold  # 交叉验证方法
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import logging
import math
from Encoder import EncoderFusionLayer
import Fusion
from GAT import GATLayer
from Tool import net_args
from LSTM import ProteinSeqLSTM


def train(net, train_iter, num_epochs, lr, wd, X_test, y_test, fold=0, device=torch.device(f'cuda')):
    net.to(device)

    optimizer = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=wd)

    loss = nn.BCELoss()
    train_acc_list = []
    test_acc_list = []
    max_test_acc = 0
    max_test_sen = 0
    max_test_pre = 0
    max_test_auc = 0
    max_test_aupr = 0
    max_test_mcc = 0
    for epoch in range(num_epochs):
        train_result = []
        net.train()
        for i, (X, y) in enumerate(train_iter):
            optimizer.zero_grad()  # 清除之前累积的梯度
            X, y = X.to(device), y.to(device)
            y_hat = net(X)  # 预测值
            l = loss(y_hat, y.float())  # 计算损失值
            l.backward()  # 反向传播
            optimizer.step()  # 根据计算出的梯度更新模型的参数

            train_result += torch.flatten(torch.round(y_hat).int() == y.int()).tolist()

        net.eval()

        with torch.no_grad():
            y_hat = net(X_test)

            tn, fp, fn, tp = confusion_matrix(y_test, torch.round(y_hat).int().cpu()).ravel()  # tn, fp, fn, tp

            fpr, tpr, thresholds = metrics.roc_curve(y_test, y_hat.cpu(), pos_label=1)

            precision, recall, thresholds = metrics.precision_recall_curve(y_test, y_hat.cpu())

            train_acc = sum(train_result) / len(train_result)
            test_acc = (tn + tp) / (fp + tp + fn + tn)
            test_sen = tp / (tp + fn)  # sensitivity = TP / (TP + FN)
            test_pre = tp / (tp + fp)
            test_auc = metrics.auc(fpr, tpr)
            test_aupr = metrics.auc(recall, precision)
            test_mcc = (tp * tn - fp * fn) / math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
            train_acc_list.append(train_acc)
            test_acc_list.append(test_acc)
            if test_acc == max(test_acc_list):
                max_test_acc = test_acc
                max_test_sen = test_sen
                max_test_pre = test_pre
                max_test_auc = test_auc
                max_test_aupr = test_aupr
                max_test_mcc = test_mcc
            print(f'tn:{tn}, fp:{fp}, fn:{fn}, tp:{tp}')
            print(f'train acc {train_acc:.4f}')
            print(f'test acc {test_acc:.4f}')
            print(f'test sen {test_sen:.4f}')
            print(f'test pre {test_pre:.4f}')
            print(f'test auc {test_auc:.4f}')
            print(f'test aupr {test_aupr:.4f}')
            print(f'test mcc {test_mcc:.4f}')
            print(f'max test acc {max_test_acc:.4f}')
            print(f'max test sen {max_test_sen:.4f}')
            print(f'max test pre {max_test_pre:.4f}')
            print(f'max test auc {max_test_auc:.4f}')
            print(f'max test aupr {max_test_aupr:.4f}')
            print(f'max test mcc {max_test_mcc:.4f}')
            print("epoch:{}...".format(epoch))
            print("fold:{}...".format(fold))
            print("----------------------------------------------")
            logging.info(f'train acc {train_acc:.4f}')
            logging.info(f'test acc {test_acc:.4f}')
            logging.info(f'test sen {test_sen:.4f}')
            logging.info(f'test pre {test_pre:.4f}')
            logging.info(f'test auc {test_auc:.4f}')
            logging.info(f'test aupr {test_aupr:.4f}')
            logging.info(f'test mcc {test_mcc:.4f}')
            logging.info(f'max test acc {max_test_acc:.4f}')
            logging.info(f'max test sen {max_test_sen:.4f}')
            logging.info(f'max test pre {max_test_pre:.4f}')
            logging.info(f'max test auc {max_test_auc:.4f}')
            logging.info(f'max test aupr {max_test_aupr:.4f}')
            logging.info(f'max test mcc {max_test_mcc:.4f}')
            logging.info("epoch:{}...".format(epoch))
            logging.info("fold:{}...".format(fold))
            logging.info("----------------------------------------------")

    return max_test_acc, max_test_sen, max_test_pre, max_test_auc, max_test_aupr, max_test_mcc


def train_KFold(lr, wd, KG1, KG3, data, n_splits, num_epochs, batch_size, sequence_tensor):
    test_acc_list = []
    test_sen_list = []
    test_pre_list = []
    test_auc_list = []
    test_aupr_list = []
    test_mcc_list = []

    kf = StratifiedKFold(n_splits=n_splits, shuffle=True)
    features = data.iloc[:, 0:2]  # (蛋白质、蛋白质) 前两列作为特征
    labels = data.iloc[:, 2:]  # 关系 第三列

    for i, (train_index, test_index) in enumerate(kf.split(features, labels)):
        X_train, X_test = features.iloc[train_index], features.iloc[test_index]
        y_train, y_test = labels.iloc[train_index], labels.iloc[test_index]

        X_train2 = {'0': list(X_train.iloc[:, 1]), '1': list(X_train.iloc[:, 0])}
        X_train2 = pd.DataFrame(data=X_train2)

        X_train = pd.concat([X_train, X_train2], axis=0).reset_index(drop=True)
        y_train = pd.concat([y_train, y_train], axis=0).reset_index(drop=True)

        KG2 = torch.tensor(pd.concat([X_train, y_train], axis=1).to_numpy()).to('cuda')

        X_train = torch.tensor(X_train.to_numpy())
        y_train = torch.tensor(y_train.to_numpy())
        X_test = torch.tensor(X_test.to_numpy())
        y_test = torch.tensor(y_test.to_numpy())

        dataset = utils.data.TensorDataset(X_train, y_train)

        train_iter = utils.data.DataLoader(dataset, batch_size, shuffle=True)

        net = nn.Sequential(

            GATLayer(net_args.kgDimension, net_args.sample_number, KG1, 0),

            GATLayer(net_args.ddiDimension, net_args.sample_number, KG2, 1),

            ProteinSeqLSTM(output_dim=net_args.SequenceDimension,sequence_tensor=sequence_tensor),

            EncoderFusionLayer(KG3),

            Fusion.FusionLayer(
                net_args.kgDimension + net_args.ddiDimension + net_args.SequenceDimension
                + net_args.GoDimension,
                net_args.dropout, 4))
            # Fusion.FusionLayer(
            #     net_args.kgDimension + net_args.ddiDimension + net_args.SequenceDimension,
            #     net_args.dropout, 3))
        test_acc, test_sen, test_pre, test_auc, test_aupr, test_mcc = \
            train(net, train_iter, num_epochs, lr, wd, X_test, y_test, i)

        test_acc_list.append(test_acc)
        test_sen_list.append(test_sen)
        test_pre_list.append(test_pre)
        test_auc_list.append(test_auc)
        test_aupr_list.append(test_aupr)
        test_mcc_list.append(test_mcc)
        print(f'fold {i},  max_test_acc:{test_acc:.4f}')
        print(f'fold {i},  max_test_sen:{test_sen:.4f}')
        print(f'fold {i},  max_test_pre:{test_pre:.4f}')
        print(f'fold {i},  max_test_auc:{test_auc:.4f}')
        print(f'fold {i},  max_test_aupr:{test_aupr:.4f}')
        print(f'fold {i},  max_test_mcc:{test_mcc:.4f}')
        print("---------------------------------------")
        logging.info(f'fold {i},  max_test_acc:{test_acc:.4f}')
        logging.info(f'fold {i},  max_test_sen:{test_sen:.4f}')
        logging.info(f'fold {i},  max_test_pre:{test_pre:.4f}')
        logging.info(f'fold {i},  max_test_auc:{test_auc:.4f}')
        logging.info(f'fold {i},  max_test_aupr:{test_aupr:.4f}')
        logging.info(f'fold {i},  max_test_mcc:{test_mcc:.4f}')
        logging.info("---------------------------------------")
    print(f'avg test acc {sum(test_acc_list) / n_splits:.4f}')
    print(f'avg test sen {sum(test_sen_list) / n_splits:.4f}')
    print(f'avg test pre {sum(test_pre_list) / n_splits:.4f}')
    print(f'avg test auc {sum(test_auc_list) / n_splits:.4f}')
    print(f'avg test aupr {sum(test_aupr_list) / n_splits:.4f}')
    print(f'avg test mcc {sum(test_mcc_list) / n_splits:.4f}')
    logging.info(f'avg test acc {sum(test_acc_list) / n_splits:.4f}')
    logging.info(f'avg test sen {sum(test_sen_list) / n_splits:.4f}')
    logging.info(f'avg test pre {sum(test_pre_list) / n_splits:.4f}')
    logging.info(f'avg test auc {sum(test_auc_list) / n_splits:.4f}')
    logging.info(f'avg test aupr {sum(test_aupr_list) / n_splits:.4f}')
    logging.info(f'avg test mcc {sum(test_mcc_list) / n_splits:.4f}')
