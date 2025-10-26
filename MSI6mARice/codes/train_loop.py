#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
@Project     : 6mA_G_micro
@File        : train_loop.py
@Author      : Mengya Liu
@Description :

"""
print(__doc__)


import numpy as np
import torch
from tqdm.auto import tqdm
import metrics as metrics


def Validate(model, device, test_loader, criterion):
    model.eval()
    y_all = []
    p_all = []
    l_all = []
    with torch.no_grad():
        for batch_idx, batch_data in tqdm(enumerate(test_loader), disable=False, total=len(test_loader)):
            X_mg, Adj_mg, X_bert, y_mg, _ = batch_data
            # X_mg, Adj_mg, y_mg = X_mg.to(device), Adj_mg.to(device), y_mg.to(device)
            X_mg, Adj_mg, X_bert, y_mg = X_mg.to(device), Adj_mg.to(device), X_bert.to(device), y_mg.unsqueeze(1).to(device)
            output = model(X_mg, Adj_mg, X_bert)
            loss = criterion(output, y_mg)
            prob = torch.sigmoid(output)

            y_np = y_mg.to(device='cpu', dtype=torch.long).numpy()
            p_np = prob.to(device='cpu').detach().numpy()
            l_np = loss.item()

            y_all.append(y_np)
            p_all.append(p_np)
            l_all.append(l_np)

        y_all = np.concatenate(y_all)
        p_all = np.concatenate(p_all)
        l_all = np.array(l_all)

        met = metrics.MLMetrics()
        met.update(y_all, p_all, [l_all.mean()])

        return met, y_all, p_all
