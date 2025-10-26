#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
@Project     : 6mA_GAE
@File        : random_select_data.py
@Author      : Mengya Liu
@Description :

"""
print(__doc__)

import os
import sys
import argparse
import random


def select_data(data, num):
    random.seed(3)
    random.shuffle(data)
    # select_data = data[:num]
    select_data = data[-num:]
    return select_data


def select_train_indep_data(data, num):
    random.seed(3)
    random.shuffle(data)
    select_train_data = data[:num]
    select_indep_data = data[num:]
    return select_train_data, select_indep_data


def read_write(negative_path, output_dir, num, chr_cls=False, have_column=True):
    if chr_cls:
        file_name_temp = os.path.split(output_dir)[-1]
        folder_path = os.path.split(output_dir)[:-1][0]

        chr_list = ['chr1', 'chr2', 'chr3', 'chr4', 'chr5', 'chr6',
                    'chr7', 'chr8', 'chr9', 'chr10', 'chr11', 'chr12']

        if len(num) != len(chr_list):
            raise

        chr_num_dict = {}
        for item in range(len(chr_list)):
            chr_num_dict[chr_list[item]] = num[item]

        for chr_i, num_i in chr_num_dict.items():
            output_path = folder_path + "/" + chr_i + "_" + file_name_temp + str(num_i) + ".txt"
            with open(negative_path, 'r') as fIN, open(output_path, 'w') as fOUT:

                if have_column:
                    next(fIN)

                tempChr = [line for line in fIN if chr_i == line.split('\t')[0]]
                print("The number of " + chr_i + " in file " + negative_path + ": " + str(len(tempChr)))
                select = select_data(tempChr, num_i)
                print("The selected number in " + chr_i + " is: " + str(len(select)))
                print("Saved path: " + output_path)
                fOUT.write("data,label\n")
                for i in select:
                    fOUT.write(i)
    else:
        output_path = output_dir + ".txt"
        with open(negative_path, 'r') as fIN, open(output_path, 'w') as fOUT:
            fOUT.write("data,label\n")

            if have_column:
                next(fIN)

            for num_i in num:
                data = fIN.readlines()
                select = select_data(data, num_i)
                print("The selected number in file " + negative_path + " is: " + str(len(select)))

                for i in select:
                    fOUT.write(i)


def read_write_train_indep(negative_path, output_dir1, output_dir2, num):

    train_output_path = output_dir1 + ".txt"
    indep_output_path = output_dir2 + ".txt"
    with open(negative_path, 'r') as fIN, open(train_output_path, 'w') as fOUTtrain, open(indep_output_path, 'w') as fOUTindep:
        # fOUTtrain.write("data,label\n")
        # fOUTindep.write("data,label\n")
        next(fIN)
        fOUTtrain.write("data,label\n")
        fOUTindep.write("data,label\n")
        for num_i in num:
            data = fIN.readlines()
            select_train_data, select_indep_data = select_train_indep_data(data, num_i)
            print("The selected train number in file " + negative_path + " is: " + str(len(select_train_data)))
            print("The selected indep test number in file " + negative_path + " is: " + str(len(select_indep_data)))

            for i in select_train_data:
                fOUTtrain.write(i)

            for j in select_indep_data:
                fOUTindep.write(j)


def main():
    if not os.path.exists(args.input):
        print("The input data not exist! Error\n")
        sys.exit()

    # read_write(args.input, args.output, args.number, args.chr_cls)
    read_write_train_indep(args.input, args.output1, args.output2, args.number)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Manual')
    parser.add_argument('-i', '--input', type=str, help='6mA data')
    parser.add_argument('-o1', '--output1', type=str, help='train output name (no suffixes included)')
    parser.add_argument('-o2', '--output2', type=str, help='indep output name (no suffixes included)')
    parser.add_argument('-n', '--number', nargs='+', type=int, help='selected number or list number')
    # parser.add_argument('-cls', '--chr_cls', type=bool, help='classification by chromosome', default=False)
    args = parser.parse_args()

    main()
