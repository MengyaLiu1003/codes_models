#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
@Project     : MGF6mARice
@File        : pred
@Author      : Mengya Liu
@Description :

"""
print(__doc__)

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
# os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import matplotlib as mpl

mpl.use('Agg')

from tensorflow.keras.models import load_model
import pandas as pd
import numpy as np
from sklearn.metrics import confusion_matrix, recall_score, matthews_corrcoef, roc_curve, roc_auc_score, auc, precision_recall_curve
import sys
from rdkit import Chem

import os.path
import gc
import warnings

warnings.filterwarnings("ignore")


def basesDict():
    # Obtain keys-values of A, T, G, C (dictionary)
    baseDict = {}
    with open('../../data/basesSMILES/ATGCU.dict', 'r') as f:
        for line in f:
            line = line.strip().split(',')
            baseDict[line[0]] = line[1]

    return baseDict


def atom_feature(atom):
    return np.array(one_of_k_encoding_unk(atom.GetSymbol(),
                                          ['C', 'N', 'O']) +
                    one_of_k_encoding(atom.GetDegree(), [1, 2, 3]) +
                    one_of_k_encoding(atom.GetTotalNumHs(), [0, 1, 2, 3]) +
                    one_of_k_encoding(atom.GetImplicitValence(), [0, 1, 2, 3]) +
                    [atom.GetIsAromatic()] + get_ring_info(atom))  ## sum: 17


def one_of_k_encoding(x, allowable_set):
    if x not in allowable_set:
        raise Exception("input {0} not in allowable set{1}:".format(x, allowable_set))
    return list(map(lambda s: x == s, allowable_set))


def one_of_k_encoding_unk(x, allowable_set):
    """Maps inputs not in the allowable set to the last element."""
    if x not in allowable_set:
        x = allowable_set[-1]
    return list(map(lambda s: x == s, allowable_set))


def get_ring_info(atom):
    ring_info_feature = []
    for i in range(5, 7):  # A: 5,6
        if atom.IsInRingSize(i):
            ring_info_feature.append(1)
        else:
            ring_info_feature.append(0)
    return ring_info_feature


def norm_Adj(adjacency):

    I = np.array(np.eye(adjacency.shape[0]))
    adj_hat = adjacency + I
    """
    D^(-1/2) * (A + I) * D^(-1/2)
    """
    D_hat = np.diag(np.power(np.array(adj_hat.sum(1)), -0.5).flatten(), 0)
    adj_Norm = adj_hat.dot(D_hat).transpose().dot(D_hat)

    return adj_Norm


def norm_fea(features):

    norm_fea = features / features.sum(1).reshape(-1, 1)

    return norm_fea


def convert_to_graph(seq):
    baseDict = basesDict()
    maxNumAtoms = 11  # G has the maxNumAtoms

    # Mol
    graphFeaturesOneSeq = []
    seqSMILES = [baseDict[b] for b in seq]
    for baseSMILES in seqSMILES:
        DNA_mol = Chem.MolFromSmiles(baseSMILES)
        # Adj
        AdjTmp = Chem.GetAdjacencyMatrix(DNA_mol)  # == number of atom
        AdjNorm = norm_Adj(AdjTmp)

        # Feature
        if AdjNorm.shape[0] <= maxNumAtoms:
            # Feature-preprocessing
            graphFeature = np.zeros((maxNumAtoms, 17))
            nodeFeatureTmp = []
            for atom in DNA_mol.GetAtoms():
                nodeFeatureTmp.append(atom_feature(atom))  ### atom features only
            nodeFeatureTmp = norm_fea(np.asarray(nodeFeatureTmp))
            graphFeature[0:len(nodeFeatureTmp), 0:17] = np.dot(AdjNorm.T, nodeFeatureTmp)  ### 0 padding for feature-set
            graphFeaturesOneSeq.append(graphFeature)

    graphFeaturesOneSeq = np.asarray(graphFeaturesOneSeq, dtype=np.float32)

    return graphFeaturesOneSeq  # (n, 41, 11, 17)


def dataProcessing(path):
    data = pd.read_csv(path)
    X = []
    for line in data['data']:
        seq = line.strip('\n')
        graphFeatures = convert_to_graph(seq)
        X.append(graphFeatures)
    X = np.asarray(X)  # (bs, 11 ,17)
    y = np.array(data['label'], dtype=np.int32)

    return X, y


def prepareData(PositiveCSV):

    Positive_X, Positive_y = dataProcessing(PositiveCSV)

    return Positive_X, Positive_y


def shuffleData(X, y):

    index = [i for i in range(len(X))]
    np.random.seed(0)
    np.random.shuffle(index)
    X = X[index]
    y = y[index]

    return X, y


def calculateScore(X, y, model, OutputFile):
    """
    :param X         : data
    :param y         : labels
    :param model     : model
    :param OutputFile: output file about predict results
    :return          : metrics
    """
    score = model.evaluate(X, y)
    pred_y = model.predict(X)

    with open(OutputFile, 'w') as fOUT:
        for index in range(len(y)):
            fOUT.write(str(y[index])+'\t'+str(pred_y[index][0])+'\n')

    accuracy = score[1]

    tempLabel = [(0 if i < 0.5 else 1) for i in pred_y]
    confusion = confusion_matrix(y, tempLabel)

    TN, FP, FN, TP = confusion.ravel()
    sensitivity = recall_score(y, tempLabel)
    specificity = TN / float(TN + FP)
    MCC = matthews_corrcoef(y, tempLabel)
    F1Score = (2 * TP) / float(2 * TP + FP + FN)
    precision = TP / float(TP + FP)

    pred_y = pred_y.reshape((-1,))

    ROCArea = roc_auc_score(y, pred_y)
    fpr, tpr, thresholds = roc_curve(y, pred_y)

    precisionPR, recallPR, _ = precision_recall_curve(y, pred_y)
    aupr = auc(recallPR, precisionPR)

    return {'sn': sensitivity, 'sp': specificity, 'acc': accuracy, 'MCC': MCC, 'AUC': ROCArea, 'precision': precision,
            'F1': F1Score, 'fpr': fpr, 'tpr': tpr, 'thresholds': thresholds, 'AUPR': aupr, 'precisionPR': precisionPR,
            'recallPR': recallPR, 'y_real': y, 'y_pred': pred_y}


def performanceOutput(result, OutputDir, prefix):
    file = open(OutputDir + '/performance_' + prefix + '.txt', 'w')
    file.write('results\n')
    for j in ['sn', 'sp', 'acc', 'MCC', 'AUC', 'AUPR', 'precision', 'F1']:
        file.write(j + ' : mean : ' + str(result[j]) + '\n')
    file.write('\n\n______________________________\n')
    file.close()


def funciton(InputCSV, ModelDir, OutputDir):

    indep_test_XO = InputCSV + "/O.sativaL/all_data.txt"
    indep_test_XO, indep_test_yO = prepareData(indep_test_XO)
    indep_test_XA = InputCSV + "/A.thaliana/all_data.txt"
    indep_test_XA, indep_test_yA = prepareData(indep_test_XA)
    indep_test_XD = InputCSV + "/D.melanogaster/all_data.txt"
    indep_test_XD, indep_test_yD = prepareData(indep_test_XD)
    indep_test_XR = InputCSV + "/R.chinensis/all_data.txt"
    indep_test_XR, indep_test_yR = prepareData(indep_test_XR)

    model = load_model(ModelDir + "/MGF6mARice_final_model.h5")

    resultO = calculateScore(indep_test_XO, indep_test_yO, model, OutputDir + "/indep_test_y_predy_O.sativaL.txt")
    resultA = calculateScore(indep_test_XA, indep_test_yA, model, OutputDir + "/indep_test_y_predy_A.thaliana.txt")
    resultD = calculateScore(indep_test_XD, indep_test_yD, model, OutputDir + "/indep_test_y_predy_D.melanogaster.txt")
    resultR = calculateScore(indep_test_XR, indep_test_yR, model, OutputDir + "/indep_test_y_predy_R.chinensis.txt")

    performanceOutput(resultO, OutputDir, 'O.sativaL')
    performanceOutput(resultA, OutputDir, 'A.thaliana')
    performanceOutput(resultD, OutputDir, 'D.melanogaster')
    performanceOutput(resultR, OutputDir, 'R.chinensis')

    del model
    gc.collect()


def check_file(fileCSV, ModelDir, OutputDir):
    if not os.path.exists(OutputDir):
        print("The OutputDir not exist! Make new folder\n")
        os.makedirs(OutputDir)
    if not os.path.exists(fileCSV) or not os.path.exists(ModelDir):
        print("The csv data not exist! Error\n")
        sys.exit()


def main():

    file_in = "../../data/IndependentData"

    ModelDir = "../results/indep"
    OutputDir = "../results/indep/test"
    check_file(file_in, ModelDir, OutputDir)
    funciton(file_in, ModelDir, OutputDir)


if __name__ == "__main__":
    main()
