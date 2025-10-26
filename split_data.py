#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
@Project     : test_pyg_data
@File        : split_data.py
@Author      : Mengya Liu
@Description :
"""
print(__doc__)


from sklearn.model_selection import KFold
import numpy as np
import pandas as pd
import os


def shuffleData(X):

    index = [i for i in range(len(X))]
    np.random.seed(0)
    np.random.shuffle(index)
    X = X[index]

    return X


def kfoldSplit(n_splits, samples):
    """
    Usage
    ----------
    store and write the train data and test data in each fold
    train_index and test_index are the index of samples, rather than the elements.
    samples should be the numpy form
    """
    all_splitted_train_samples = []
    all_splitted_test_samples = []
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=1)
    for i, (train_index, test_index) in enumerate(kf.split(samples)):
        all_splitted_train_samples.append(samples[train_index])
        all_splitted_test_samples.append(samples[test_index])
    return all_splitted_train_samples, all_splitted_test_samples


def generate_fold_dataset(n_splits, pos_samples_path, neg_samples_path, kfold_root_path):
    """
    Usage
    ----------
    generating train_data.txt and test_data.txt for each fold
    """
    pos_seqs = pd.read_csv(pos_samples_path)['data'].values
    neg_seqs = pd.read_csv(neg_samples_path)['data'].values

    pos_label = pd.read_csv(pos_samples_path)['label'].values
    neg_label = pd.read_csv(neg_samples_path)['label'].values

    pos_samples = np.stack((pos_seqs, pos_label), axis=1)
    neg_samples = np.stack((neg_seqs, neg_label), axis=1)

    splitted_pos_train_samples_bag, splitted_pos_test_samples_bag = kfoldSplit(n_splits=n_splits, samples=pos_samples)
    splitted_neg_train_samples_bag, splitted_neg_test_samples_bag = kfoldSplit(n_splits=n_splits, samples=neg_samples)
    for i in range(n_splits):
        batch_pos_train_samples = splitted_pos_train_samples_bag[i]
        batch_neg_train_samples = splitted_neg_train_samples_bag[i]
        batch_train_samples = np.vstack((batch_pos_train_samples, batch_neg_train_samples))
        batch_pos_test_samples = splitted_pos_test_samples_bag[i]
        batch_neg_test_samples = splitted_neg_test_samples_bag[i]
        batch_test_samples = np.vstack((batch_pos_test_samples, batch_neg_test_samples))

        batch_test_samples = shuffleData(batch_test_samples)
        batch_train_samples = shuffleData(batch_train_samples)

        fold_dir_path = os.path.join(kfold_root_path, 'fold' + str(i))
        if os.path.exists(fold_dir_path):
            print('fold_{}, exist ...'.format(i))

        else:
            print('fold_{} not found, making it...'.format(i))
            os.makedirs(fold_dir_path)
        fold_train_path = os.path.join(fold_dir_path, 'train_data.txt')
        fold_test_path = os.path.join(fold_dir_path, 'valid_data.txt')
        fold_train_data_df = pd.DataFrame(batch_train_samples, columns=['data', 'label'])
        fold_test_data_df = pd.DataFrame(batch_test_samples, columns=['data', 'label'])
        fold_train_data_df.to_csv(fold_train_path, sep=',', index=False)
        fold_test_data_df.to_csv(fold_test_path, sep=',', index=False)


# Example
n_splits = 10

pos_samples_path = './train_pos.txt'
neg_samples_path = './train_neg.txt'
kfold_root_path = './10folds'
generate_fold_dataset(n_splits, pos_samples_path, neg_samples_path, kfold_root_path)
