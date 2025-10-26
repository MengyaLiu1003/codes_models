#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
@Project     : 6mA_G_micro
@File        : data_load_processing.py
@Author      : Mengya Liu
@Date        : 2024/10/29 20:43
@Description :

"""
print(__doc__)

import torch
import numpy as np
import pandas as pd
from gen_bert_embedding import DNABert
from utils import toTensorDataset5
from micro_features import obtain_seq_X_Adj


def shuffleData(X1, y):
    """
    :param X: data
    :param y: labels
    :return : data and labels after shuffle
    """
    index = [i for i in range(len(X1))]
    np.random.seed(0)
    np.random.shuffle(index)
    X1 = X1[index]
    y = y[index]

    return [torch.tensor(X1), torch.LongTensor(y)]


def dataMGDenseProcessing(path):
    """
    Read the data, and then encode the DNA molecular graph feature.
    """
    data = pd.read_csv(path)
    X = []
    denseAdj = []
    for line in data['data']:
        seq = line.strip('\n')
        adjsOneSeq, featuresOneSeq = obtain_seq_X_Adj(seq)
        X.append(featuresOneSeq)
        denseAdj.append(adjsOneSeq)
    X = np.asarray(X, dtype=np.float32)
    denseAdj = np.asarray(denseAdj, dtype=np.float32)
    y = np.array(data['label'], dtype=np.int32)
    return X, denseAdj, y


def data_process_eachSet(opt, valid_data_path):
    BERT_model_path = opt.BERT_model_path
    device = opt.device

    # micro
    X_mg_valid, mg_Adj_valid, y_mg_valid = dataMGDenseProcessing(valid_data_path)

    valid_bert_embedding, valid_label = DNABert(valid_data_path, BERT_model_path, device, 6)
    valid_bert_embedding = valid_bert_embedding.transpose([0, 2, 1])

    valid_dataset = toTensorDataset5(X_mg_valid, mg_Adj_valid, y_mg_valid, valid_bert_embedding, valid_label)

    return valid_dataset, y_mg_valid
