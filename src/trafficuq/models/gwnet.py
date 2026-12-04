# Adapted from Graph WaveNet, https://github.com/nnzhan/Graph-WaveNet
# (model.py and util.asym_adj at commit 6b162e80c59a1d494809252eca055cff93dc66b1).
#
# MIT License
#
# Copyright (c) <2019> <Zonghan Wu>
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
#
# Changes from upstream (traffic-uq project, 2026):
#  - gate/residual/skip convolutions are nn.Conv2d (upstream used nn.Conv1d with 2-D kernels,
#    which current PyTorch rejects); same shapes and parameters otherwise.
#  - removed torch.autograd.Variable and the unused random/aptinit branches; adaptive adjacency
#    node embeddings are registered parameters created with the module.
#  - new quantile head (QuantileGWNet): end_conv_2 outputs horizon x n_quantiles channels, mapped to
#    non-crossing quantiles (median + cumulative softplus gaps).
#  - asym_adj re-implemented with numpy (dense) instead of scipy.sparse.
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def asym_adj(adj: np.ndarray) -> np.ndarray:
    """Row-normalised transition matrix D^-1 A (upstream util.asym_adj)."""
    rowsum = adj.sum(1)
    d_inv = np.zeros_like(rowsum, dtype=np.float64)
    nz = rowsum != 0
    d_inv[nz] = 1.0 / rowsum[nz]
    return (d_inv[:, None] * adj).astype(np.float32)


def double_transition(adj: np.ndarray) -> list[np.ndarray]:
    """Forward and backward transition matrices, as in upstream 'doubletransition'."""
    return [asym_adj(adj), asym_adj(adj.T)]


class nconv(nn.Module):
    def forward(self, x, A):
        return torch.einsum("ncvl,vw->ncwl", (x, A)).contiguous()


class linear(nn.Module):
    def __init__(self, c_in, c_out):
        super().__init__()
        self.mlp = nn.Conv2d(c_in, c_out, kernel_size=(1, 1), bias=True)

    def forward(self, x):
        return self.mlp(x)


class gcn(nn.Module):
    def __init__(self, c_in, c_out, dropout, support_len=3, order=2):
        super().__init__()
        self.nconv = nconv()
        self.mlp = linear((order * support_len + 1) * c_in, c_out)
        self.dropout = dropout
        self.order = order

    def forward(self, x, support):
        out = [x]
        for a in support:
            x1 = self.nconv(x, a)
            out.append(x1)
            for _ in range(2, self.order + 1):
                x2 = self.nconv(x1, a)
                out.append(x2)
                x1 = x2
        h = self.mlp(torch.cat(out, dim=1))
        return F.dropout(h, self.dropout, training=self.training)


class gwnet(nn.Module):
    def __init__(self, num_nodes, dropout=0.3, supports=None, gcn_bool=True, addaptadj=True, in_dim=2,
                 out_dim=12, residual_channels=32, dilation_channels=32, skip_channels=256, end_channels=512,
                 kernel_size=2, blocks=4, layers=2):
        super().__init__()
        self.dropout = dropout
        self.blocks = blocks
        self.layers = layers
        self.gcn_bool = gcn_bool
        self.addaptadj = addaptadj

        self.filter_convs = nn.ModuleList()
        self.gate_convs = nn.ModuleList()
        self.residual_convs = nn.ModuleList()
        self.skip_convs = nn.ModuleList()
        self.bn = nn.ModuleList()
        self.gconv = nn.ModuleList()

        self.start_conv = nn.Conv2d(in_dim, residual_channels, kernel_size=(1, 1))
        # fixed supports are buffers so they move with .to(device)
        supports = supports or []
        for k, a in enumerate(supports):
            self.register_buffer(f"support_{k}", torch.as_tensor(a, dtype=torch.float32))
        self.n_fixed = len(supports)
        self.supports_len = self.n_fixed
        if gcn_bool and addaptadj:
            self.nodevec1 = nn.Parameter(torch.randn(num_nodes, 10))
            self.nodevec2 = nn.Parameter(torch.randn(10, num_nodes))
            self.supports_len += 1

        receptive_field = 1
        for _ in range(blocks):
            additional_scope = kernel_size - 1
            new_dilation = 1
            for _ in range(layers):
                self.filter_convs.append(nn.Conv2d(residual_channels, dilation_channels,
                                                   kernel_size=(1, kernel_size), dilation=new_dilation))
                self.gate_convs.append(nn.Conv2d(residual_channels, dilation_channels,
                                                 kernel_size=(1, kernel_size), dilation=new_dilation))
                self.residual_convs.append(nn.Conv2d(dilation_channels, residual_channels, kernel_size=(1, 1)))
                self.skip_convs.append(nn.Conv2d(dilation_channels, skip_channels, kernel_size=(1, 1)))
                self.bn.append(nn.BatchNorm2d(residual_channels))
                new_dilation *= 2
                receptive_field += additional_scope
                additional_scope *= 2
                if self.gcn_bool:
                    self.gconv.append(gcn(dilation_channels, residual_channels, dropout,
                                          support_len=self.supports_len))

        self.end_conv_1 = nn.Conv2d(skip_channels, end_channels, kernel_size=(1, 1), bias=True)
        self.end_conv_2 = nn.Conv2d(end_channels, out_dim, kernel_size=(1, 1), bias=True)
        self.receptive_field = receptive_field

    def supports(self) -> list[torch.Tensor]:
        return [getattr(self, f"support_{k}") for k in range(self.n_fixed)]

    def forward(self, input):
        """input: (B, in_dim, N, T) -> (B, out_dim, N, 1)"""
        in_len = input.size(3)
        x = F.pad(input, (self.receptive_field - in_len, 0, 0, 0)) if in_len < self.receptive_field else input
        x = self.start_conv(x)
        skip = 0

        supports = self.supports()
        if self.gcn_bool and self.addaptadj:
            adp = F.softmax(F.relu(torch.mm(self.nodevec1, self.nodevec2)), dim=1)
            supports = supports + [adp]

        for i in range(self.blocks * self.layers):
            residual = x
            filt = torch.tanh(self.filter_convs[i](residual))
            gate = torch.sigmoid(self.gate_convs[i](residual))
            x = filt * gate
            s = self.skip_convs[i](x)
            skip = s + (skip[:, :, :, -s.size(3):] if torch.is_tensor(skip) else 0)
            if self.gcn_bool and len(supports) > 0:
                x = self.gconv[i](x, supports)
            else:
                x = self.residual_convs[i](x)
            x = x + residual[:, :, :, -x.size(3):]
            x = self.bn[i](x)

        x = F.relu(skip)
        x = F.relu(self.end_conv_1(x))
        return self.end_conv_2(x)


class QuantileGWNet(nn.Module):
    """Graph WaveNet with a non-crossing multi-quantile head.

    Output: (B, horizon, N, Q) in the scaled space; quantiles sorted ascending, the middle one is
    the median. Q must be odd and symmetric around the median (e.g. 0.05 ... 0.95).
    """

    def __init__(self, num_nodes: int, supports: list[np.ndarray], in_dim: int = 3, horizon: int = 12,
                 n_quantiles: int = 7, nhid: int = 32, dropout: float = 0.3):
        super().__init__()
        assert n_quantiles % 2 == 1
        self.h, self.q = horizon, n_quantiles
        self.net = gwnet(num_nodes, dropout=dropout, supports=supports, in_dim=in_dim,
                         out_dim=horizon * n_quantiles, residual_channels=nhid, dilation_channels=nhid,
                         skip_channels=nhid * 8, end_channels=nhid * 16)

    def forward(self, x):
        out = self.net(x)[..., 0]                                  # (B, H*Q, N)
        b, _, n = out.shape
        out = out.view(b, self.h, self.q, n).permute(0, 1, 3, 2)   # (B, H, N, Q)
        m = self.q // 2
        med = out[..., m:m + 1]
        gaps = F.softplus(out.float())                             # positive gaps, fp32 for stability
        up = med + torch.cumsum(gaps[..., m + 1:], dim=-1)
        lo = med - torch.flip(torch.cumsum(torch.flip(gaps[..., :m], [-1]), dim=-1), [-1])
        return torch.cat([lo, med, up], dim=-1)
