#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
@Project     : 6mA_G_micro
@File        : model.py
@Author      : Mengya Liu
@Description :

"""
print(__doc__)

import torch
import torch.nn as nn
from conv_layer import ConvBlock, ConvBlock2D
from torch_geometric.nn import DenseGraphConv, DenseGATConv


class MultiScale(nn.Module):
    def __init__(self, in_channel, out_channel):
        super(MultiScale, self).__init__()

        self.kernel1 = ConvBlock(in_channel, out_channel, kernel_size=1, same_padding=False)

        self.kernel2 = nn.Sequential(ConvBlock(in_channel, out_channel, kernel_size=1, same_padding=False, bn=False),
                                     ConvBlock(out_channel, out_channel, kernel_size=3))

        self.kernel3 = nn.Sequential(ConvBlock(in_channel, out_channel, kernel_size=1, same_padding=False),
                                     ConvBlock(out_channel, out_channel, kernel_size=5))

        self.kernel4 = nn.Sequential(nn.MaxPool1d(kernel_size=3, stride=1, padding=1),
                                     ConvBlock(in_channel, out_channel, kernel_size=1, same_padding=False))

    def forward(self, x):
        kernel1 = self.kernel1(x)
        kernel2 = self.kernel2(x)
        kernel3 = self.kernel3(x)
        kernel4 = self.kernel4(x)

        kernel_all = torch.cat([kernel1, kernel2, kernel3, kernel4], dim=1)

        return kernel_all + x


class MicroMolBERTModel(nn.Module):
    def __init__(self, n_output=1, num_features_mol=17):
        super(MicroMolBERTModel, self).__init__()

        # micro molecular
        self.micro_conv0 = ConvBlock2D(num_features_mol, 34*4, kernel_size=(1, 1), stride=(1, 1))

        # GCN encoder used for extracting base molecular graph features.
        self.gcnconv_mg1 = DenseGraphConv(in_channels=34*4, out_channels=34*4)
        self.gcnconv_mg2 = DenseGraphConv(in_channels=34*4, out_channels=34*4)
        self.gcnconv_mg3 = DenseGraphConv(in_channels=34*4, out_channels=34*4)

        self.micro_bn1 = nn.BatchNorm1d(11, momentum=0.5)  # Maybe 0.5
        self.micro_bn2 = nn.BatchNorm1d(11, momentum=0.5)
        self.micro_bn3 = nn.BatchNorm1d(11, momentum=0.5)

        self.micro_relu = nn.ReLU()

        self.micro_attention = DenseGATConv(34*4, 34*4, heads=6, concat=False)

        # BERT
        self.bert_conv0 = ConvBlock(768, 34*4, kernel_size=(1,), stride=1)

        self.multiscale = MultiScale(34*4, 34)
        self.flt = nn.Flatten()

        self.fc1 = nn.Linear((41+38) * 34*4, 16)
        self.fc2 = nn.Linear(16, n_output)

    def forward(self, X_mg, Adj_mg, X_bert):
        # micro mol
        batch_size, num_nodes, _, num_graphs = X_mg.size()

        X_mg = torch.permute(X_mg, (0, 2, 1, 3))
        X_mg = self.micro_conv0(X_mg)
        X_mg = torch.permute(X_mg, (0, 2, 1, 3))

        out_mean_mg = []

        for i in range(num_graphs):
            base_x = X_mg[:, :, :, i]  # [batch_size, num_nodes, num_features_mol]
            base_edge = Adj_mg[:, :, :, i]  # [batch_size, num_nodes, num_nodes]

            base_x = self.gcnconv_mg1(base_x, base_edge)
            base_x = self.micro_relu(base_x)
            base_x = self.micro_bn1(base_x)

            base_x = self.gcnconv_mg2(base_x, base_edge)
            base_x = self.micro_relu(base_x)
            base_x = self.micro_bn2(base_x)

            base_x = self.gcnconv_mg3(base_x, base_edge)
            base_x = self.micro_relu(base_x)
            base_x = self.micro_bn3(base_x)

            base_x = self.micro_attention(base_x, base_edge)

            # Readout function
            base_mean_embed = torch.mean(base_x, dim=1)  # [batch_size, output_dim]

            out_mean_mg.append(base_mean_embed)

        out_mean_mg = torch.stack(out_mean_mg, dim=1)  # [batch_size, num_graphs, output_dim]

        out_mean_mg = torch.permute(out_mean_mg, (0, 2, 1))

        # BERT
        bert_out = self.bert_conv0(X_bert)

        out = torch.cat([out_mean_mg, bert_out], dim=-1)
        out = self.multiscale(out)

        out = self.flt(out)
        out = self.fc1(out)
        out = self.fc2(out)

        return out
