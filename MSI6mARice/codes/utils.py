#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
@Project     : 6mA_G_micro
@File        : utils.py
@Author      : Mengya Liu
@Description :

"""
print(__doc__)


import numpy as np
import pandas as pd
import torch


def read_csv(path):
    # load sequences
    data = pd.read_csv(path)

    seqs = data['data'].to_numpy()
    labels = data['label'].to_numpy().astype(np.float32).reshape(-1, 1)
    return seqs, labels


def toTensorDataset5(X_mg, Adj_mg, y_mg, X_bert, y_bert):
    X_mg = torch.from_numpy(X_mg).float()
    Adj_mg = torch.from_numpy(Adj_mg).float()
    y_mg = torch.from_numpy(y_mg).float()
    X_bert = torch.from_numpy(X_bert).float()
    y_bert = torch.from_numpy(y_bert).float()

    # print(X.shape, y.shape)
    # print(X.type(), y.type())
    return list(zip(X_mg, Adj_mg, X_bert, y_mg, y_bert))


def param_num(model):
    num_param0 = sum(p.numel() for p in model.parameters())
    num_param1 = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("===========================")
    print("Total params:", num_param0)
    print("Trainable params:", num_param1)
    print("Non-trainable params:", num_param0 - num_param1)
    print("===========================")
