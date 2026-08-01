import torch
import pandas as pd
import logging
import time
import Tool
import HEENN_train

logName = 'MEL'
if __name__ == '__main__':
    start_time = time.time()
    logging.basicConfig(level=logging.INFO, filename='../' + logName + '.log', filemode='w',
                        format="%(message)s")

    data_KG1 = pd.read_csv("../dataset/KnowledgeGraph.csv")
    KG1 = Tool.data_preprocessing(data_KG1)

    KG1 = torch.tensor(KG1.to_numpy().astype(int)).to('cuda')  # 蛋白质与实体之间的关系(蛋白质、实体、关系)

    PPI = pd.read_csv("../dataset/event_encode.csv")  # 蛋白质与蛋白质之间的关系(蛋白质、蛋白质、关系)

    sequence_tensor = torch.load("../dataset/esm_token_embeddings512-640.pt")

    data_KG3 = pd.read_csv("../dataset/Protein_Go.csv")

    HEENN_train.train_KFold(Tool.net_args.lr, Tool.net_args.weight_decay, KG1, data_KG3, PPI, Tool.net_args.n_splits,
                            Tool.net_args.epoch,
                            Tool.net_args.batch_size,
                            sequence_tensor)

    end_time = time.time()
    print("代码运行了 {:.2f} 秒".format(end_time - start_time))
    logging.info("代码运行了 {:.2f} 秒".format(end_time - start_time))
