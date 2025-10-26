#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
@Project     : 6mA_G_micro
@File        : param.py
@Author      : Mengya Liu
@Date        : 2024/10/29 20:43
@Description :

"""
print(__doc__)


import argparse


def getDefaultPara(opt):

    opt.nfold = 10               # number of cross validation
    opt.batch_size = 256        # batch size of the model
    opt.BERT_model_path = "../../data/BERT_Model/6-new-12w-0"
    opt.exp_name = 'pred'
    opt.model_root_path = "../results/cv/"
    opt.ensemble_model = "../results/ensemble_indep/"
    opt.indep_test_input_path = "../../data/IndependentData/"

    return


def getArg():

    parser = argparse.ArgumentParser(description='rice 6mA prediction by GNN micro macro')
    parser.add_argument('-o', '--outpath', default='../results/ensemble_indep/test/',
                        type=str, help='output folder')
    parser.add_argument('--exp_name', default='cross', choices=['cross_validation', 'save_model', 'prediction'],
                        help='experiment name of cross validation or independent or prediction')
    parser.add_argument('-d', '--device', default='cuda:0', choices=['cpu', 'cuda', 'cuda:0', 'cuda:1', 'cuda:2'],
                        help='the device of the running environment, such as cpu.')
    opt = parser.parse_args()

    return opt
