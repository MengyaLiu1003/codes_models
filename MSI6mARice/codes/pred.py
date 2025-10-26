#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
@Project     : 6mA_G_micro
@File        : pred.py
@Author      : Mengya Liu
@Description :

"""
print(__doc__)


import os
import torch
import torch.nn as nn
import numpy as np
from torch.utils import data
from metrics import scores
from train_loop import Validate
from data_load_processing import data_process_eachSet
import joblib


def pred(opt):
    device = opt.device
    nfold = opt.nfold
    batch_size = opt.batch_size
    outpath = opt.outpath
    ensemble_model = opt.ensemble_model
    model_root_path = opt.model_root_path
    indep_test_input_path = opt.indep_test_input_path

    O_indep_test = os.path.join(indep_test_input_path, "O.sativaL", "all_data.txt")
    A_indep_test = os.path.join(indep_test_input_path, "A.thaliana", "all_data.txt")
    D_indep_test = os.path.join(indep_test_input_path, "D.melanogaster", "all_data.txt")
    R_indep_test = os.path.join(indep_test_input_path, "R.chinensis", "all_data.txt")
    O_indep_test_dataset, O_indep_test_y = data_process_eachSet(opt, O_indep_test)
    A_indep_test_dataset, A_indep_test_y = data_process_eachSet(opt, A_indep_test)
    D_indep_test_dataset, D_indep_test_y = data_process_eachSet(opt, D_indep_test)
    R_indep_test_dataset, R_indep_test_y = data_process_eachSet(opt, R_indep_test)
    O_indep_test_dataloader = data.DataLoader(O_indep_test_dataset, batch_size=batch_size, shuffle=False, pin_memory=True)
    A_indep_test_dataloader = data.DataLoader(A_indep_test_dataset, batch_size=batch_size, shuffle=False, pin_memory=True)
    D_indep_test_dataloader = data.DataLoader(D_indep_test_dataset, batch_size=batch_size, shuffle=False, pin_memory=True)
    R_indep_test_dataloader = data.DataLoader(R_indep_test_dataset, batch_size=batch_size, shuffle=False, pin_memory=True)
    O_test_meta = np.zeros((len(O_indep_test_dataset), nfold))
    A_test_meta = np.zeros((len(A_indep_test_dataset), nfold))
    D_test_meta = np.zeros((len(D_indep_test_dataset), nfold))
    R_test_meta = np.zeros((len(R_indep_test_dataset), nfold))

    for kfold in range(nfold):

        criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(0.3), reduction='sum')
        # model = torch.load(model_root_path + "model_" + str(kfold) + ".pth").to(device)
        model = torch.load(model_root_path + "model_" + str(kfold) + ".pth", map_location="cuda:0").to(device)

        _, O_indep_test_label, O_indep_test_score = Validate(model, device, O_indep_test_dataloader, criterion)
        _, A_indep_test_label, A_indep_test_score = Validate(model, device, A_indep_test_dataloader, criterion)
        _, D_indep_test_label, D_indep_test_score = Validate(model, device, D_indep_test_dataloader, criterion)
        _, R_indep_test_label, R_indep_test_score = Validate(model, device, R_indep_test_dataloader, criterion)

        O_test_meta[:, kfold] = O_indep_test_score.ravel()
        A_test_meta[:, kfold] = A_indep_test_score.ravel()
        D_test_meta[:, kfold] = D_indep_test_score.ravel()
        R_test_meta[:, kfold] = R_indep_test_score.ravel()

    meta_model_lr = joblib.load(ensemble_model + '/meta_model_lr.joblib')

    predict_lr_O = meta_model_lr.predict(O_test_meta)
    predict_probe_lr_O = meta_model_lr.predict_proba(O_test_meta)[:, 1]
    print("O.sativaL:")
    print(scores(O_indep_test_y, predict_probe_lr_O, outpath + "/lr_pred_testy_predy_O.sativaL.txt", outpath + "/lr_performance_O.sativaL.txt"))
    
    predict_lr_A = meta_model_lr.predict(A_test_meta)
    predict_probe_lr_A = meta_model_lr.predict_proba(A_test_meta)[:, 1]
    print("A.thaliana:")
    print(scores(A_indep_test_y, predict_probe_lr_A, outpath + "/lr_pred_testy_predy_A.thaliana.txt", outpath + "/lr_performance_A.thaliana.txt"))
    
    predict_lr_D = meta_model_lr.predict(D_test_meta)
    predict_probe_lr_D = meta_model_lr.predict_proba(D_test_meta)[:, 1]
    print("D.melanogaster:")
    print(scores(D_indep_test_y, predict_probe_lr_D, outpath + "/lr_pred_testy_predy_D.melanogaster.txt", outpath + "/lr_performance_D.melanogaster.txt"))
    
    predict_lr_R = meta_model_lr.predict(R_test_meta)
    predict_probe_lr_R = meta_model_lr.predict_proba(R_test_meta)[:, 1]
    print("R.chinensis:")
    print(scores(R_indep_test_y, predict_probe_lr_R, outpath + "/lr_pred_testy_predy_R.chinensis.txt", outpath + "/lr_performance_R.chinensis.txt"))
    
    print("Done!")
