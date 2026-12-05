# Adapted from BasicTS, https://github.com/GestaltCogTeam/BasicTS
# (src/basicts/models/STID/arch/stid_arch.py and src/basicts/modules/mlps.py::ResMLPLayer
#  at commit af710259415757970cb43cbac6a31d4aad4b13ba).
# STID: Shao et al., "Spatial-Temporal Identity: A Simple yet Effective Baseline for Multivariate
# Time Series Forecasting", CIKM 2022 (https://arxiv.org/abs/2208.05233).
#
# Copyright the BasicTS authors. Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License. You may obtain a copy of the
# License at http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software distributed under the License
# is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
# implied. See the License for the specific language governing permissions and limitations.
#
# Changes from upstream (traffic-uq project, 2026; a "modified file" under Apache-2.0 §4(b)):
#  - config dataclass replaced by constructor arguments; time-of-day / day-of-week indices are taken
#    on the input's device (upstream casts with .type(torch.LongTensor), which moves them to CPU).
#  - takes the Graph WaveNet input layout (B, 3, N, T): channel 0 = scaled flow, 1 = tod/96, 2 = dow/7.
#  - new non-crossing multi-quantile head (median + cumulative softplus gaps), as in our QuantileGWNet.
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResMLPLayer(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int, dropout: float = 0.0):
        super().__init__()
        self.fc1 = nn.Linear(hidden_size, intermediate_size)
        self.fc2 = nn.Linear(intermediate_size, hidden_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.fc2(self.dropout(F.relu(self.fc1(x)))) + x


class QuantileSTID(nn.Module):
    """STID with a 7-quantile head. Input (B, 3, N, T) -> output (B, horizon, N, Q), scaled space."""

    def __init__(self, num_nodes: int, input_len: int = 12, horizon: int = 12, n_quantiles: int = 7,
                 emb: int = 32, num_layers: int = 3, dropout: float = 0.15, steps_per_day: int = 96, extra_channels: int = 0):
        super().__init__()
        assert n_quantiles % 2 == 1
        self.h, self.q, self.spd = horizon, n_quantiles, steps_per_day
        self.spatial_emb = nn.Parameter(torch.empty(num_nodes, emb))
        self.tid_emb = nn.Parameter(torch.empty(steps_per_day, emb))
        self.diw_emb = nn.Parameter(torch.empty(7, emb))
        for p in (self.spatial_emb, self.tid_emb, self.diw_emb):
            nn.init.xavier_uniform_(p)
        self.ts_emb = nn.Linear(input_len, emb)
        # extra input channels (seasonal lags, flags) -> one more embedding, as in STID's time-series embedding
        self.extra = extra_channels
        self.extra_emb = nn.Linear(extra_channels * input_len, emb) if extra_channels else None
        hidden = (5 if extra_channels else 4) * emb
        self.encoder = nn.Sequential(*[ResMLPLayer(hidden, hidden, dropout) for _ in range(num_layers)])
        self.regression = nn.Linear(hidden, horizon * n_quantiles)

    def forward(self, x):
        b, _, n, _ = x.shape
        flow = x[:, 0]                                                       # (B, N, T)
        tod = torch.round(x[:, 1, 0, -1] * self.spd).long().clamp(0, self.spd - 1)
        dow = torch.round(x[:, 2, 0, -1] * 7).long().clamp(0, 6)
        parts = [self.extra_emb(x[:, 3:3 + self.extra].permute(0, 2, 1, 3).reshape(b, n, -1))] if self.extra else []
        hcat = torch.cat(parts + [
            self.ts_emb(flow),
            self.spatial_emb.unsqueeze(0).expand(b, -1, -1),
            self.tid_emb[tod].unsqueeze(1).expand(-1, n, -1),
            self.diw_emb[dow].unsqueeze(1).expand(-1, n, -1),
        ], dim=-1)
        out = self.regression(self.encoder(hcat))                            # (B, N, H*Q)
        out = out.view(b, n, self.h, self.q).permute(0, 2, 1, 3)             # (B, H, N, Q)
        m = self.q // 2
        med = out[..., m:m + 1]
        gaps = F.softplus(out.float())
        up = med + torch.cumsum(gaps[..., m + 1:], dim=-1)
        lo = med - torch.flip(torch.cumsum(torch.flip(gaps[..., :m], [-1]), dim=-1), [-1])
        return torch.cat([lo, med, up], dim=-1)
