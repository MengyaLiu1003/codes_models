#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
@Project     : 6mA_G_micro
@File        : main.py
@Author      : Mengya Liu
@Description :

"""
print(__doc__)


import os
from pred import pred
from param import *


def main():

    outpath = opt.outpath
    exp_name = opt.exp_name

    if not os.path.exists(outpath):
        print("The output path not exist! Create a new folder...\n")
        os.makedirs(outpath)
    if exp_name.startswith('pred'):
        pred(opt)


if __name__ == "__main__":

    opt = getArg()
    getDefaultPara(opt)
    main()
