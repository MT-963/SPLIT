"""Backends: frame features -> utterance embedding h [N, H].

`aasist`: the SSL-adapted AASIST graph backend.
  Adapted from TakHemlata/SSL_Anti-spoofing model.py @ 4acaa61dcef5f7610f43aa4d0b29c4559b970cd2 (MIT,
  (c) 2022 Hemlata Tak), arXiv:2202.12233, which adapts clovaai/aasist (MIT, (c) 2021 NAVER Corp.).
  Licence texts: THIRD_PARTY_LICENSES.md.
  Deviations from upstream:
  1. BatchNorm -> LayerNorm, so no sample's features depend on the batch composition. Axes:
     input map [N,1,F,T]: over F, per frame; convolutional maps [N,C,F,T]: over C, per (f,t) position;
     graph nodes [N,V,D]: over D, per node.
  2. Upstream residual blocks compute norm1+SELU and then overwrite the result (`conv1(x)`), so norm1 is
     dead code. The same computation is kept and the unused layer is removed.
  3. The 2-way output layer is dropped; the 5*32 readout before it is h.
  4. Upstream applies dropout 0.5 to the readout. Here `readout_dropout` defaults to 0: independent
     masks on two views of one parent put noise into L_inv and can satisfy the variance hinge without
     any real spread. The value is the same for presets A-E.
  5. The frequency-node count comes from the projection size instead of the constant 42.
`meanstd`: masked mean/std pooling with a learned projection. A control, not a graph model.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from .frontends import FrameFeatures


class BackendError(RuntimeError):
    pass


# ------------------------------------------------------------------ AASIST building blocks
class ChannelNorm(nn.Module):
    """LayerNorm over the channel axis of [N, C, F, T]."""

    def __init__(self, channels: int):
        super().__init__()
        self.norm = nn.LayerNorm(channels)

    def forward(self, x):
        return self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class ResidualBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int):
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, c_out, (2, 3), padding=(1, 1))
        self.norm = ChannelNorm(c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, (2, 3), padding=(0, 1))
        self.skip = nn.Conv2d(c_in, c_out, (1, 3), padding=(0, 1)) if c_in != c_out else nn.Identity()

    def forward(self, x):
        return self.conv2(F.selu(self.norm(self.conv1(x)))) + self.skip(x)


def _attention_vector(dim: int) -> nn.Parameter:
    return nn.Parameter(nn.init.xavier_normal_(torch.empty(dim, 1)))


def _pairwise(x):
    return x.unsqueeze(2) * x.unsqueeze(1)            # [N, V, V, D]


class GraphAttention(nn.Module):
    """Homogeneous graph attention over spectral or temporal nodes."""

    def __init__(self, d_in: int, d_out: int, temperature: float):
        super().__init__()
        self.att_proj, self.att_weight = nn.Linear(d_in, d_out), _attention_vector(d_out)
        self.with_att, self.without_att = nn.Linear(d_in, d_out), nn.Linear(d_in, d_out)
        self.norm, self.drop, self.temperature = nn.LayerNorm(d_out), nn.Dropout(0.2), temperature

    def forward(self, x):
        x = self.drop(x)
        att = (torch.tanh(self.att_proj(_pairwise(x))) @ self.att_weight).squeeze(-1)
        att = torch.softmax(att / self.temperature, dim=1)       # upstream normalises over dim=-2 of [N,V,V,1]
        return F.selu(self.norm(self.with_att(att @ x) + self.without_att(x)))


class HeterogeneousGraphAttention(nn.Module):
    """Attention across temporal and spectral nodes plus a directed update of the global (stack) node."""

    def __init__(self, d_in: int, d_out: int, temperature: float):
        super().__init__()
        self.proj_t, self.proj_s = nn.Linear(d_in, d_in), nn.Linear(d_in, d_in)
        self.att_proj, self.att_proj_m = nn.Linear(d_in, d_out), nn.Linear(d_in, d_out)
        self.w_tt, self.w_ss, self.w_ts, self.w_m = (_attention_vector(d_out) for _ in range(4))
        self.with_att, self.without_att = nn.Linear(d_in, d_out), nn.Linear(d_in, d_out)
        self.with_att_m, self.without_att_m = nn.Linear(d_in, d_out), nn.Linear(d_in, d_out)
        self.norm, self.drop, self.temperature = nn.LayerNorm(d_out), nn.Dropout(0.2), temperature

    def forward(self, t, s, master):
        n_t = t.shape[1]
        x = self.drop(torch.cat([self.proj_t(t), self.proj_s(s)], 1))
        e = torch.tanh(self.att_proj(_pairwise(x)))
        top = torch.cat([e[:, :n_t, :n_t] @ self.w_tt, e[:, :n_t, n_t:] @ self.w_ts], 2)
        bottom = torch.cat([e[:, n_t:, :n_t] @ self.w_ts, e[:, n_t:, n_t:] @ self.w_ss], 2)
        att = torch.softmax(torch.cat([top, bottom], 1).squeeze(-1) / self.temperature, dim=1)
        att_m = torch.softmax(torch.tanh(self.att_proj_m(x * master)) @ self.w_m / self.temperature, dim=1)
        master = self.with_att_m(att_m.transpose(1, 2) @ x) + self.without_att_m(master)
        x = F.selu(self.norm(self.with_att(att @ x) + self.without_att(x)))
        return x[:, :n_t], x[:, n_t:], master


class GraphPool(nn.Module):
    """Keep the top `ratio` nodes by a learned sigmoid score, scaling nodes by that score."""

    def __init__(self, dim: int, ratio: float):
        super().__init__()
        self.score, self.drop, self.ratio = nn.Linear(dim, 1), nn.Dropout(0.3), ratio

    def forward(self, h):
        scores = torch.sigmoid(self.score(self.drop(h)))
        keep = max(int(h.shape[1] * self.ratio), 1)
        idx = torch.topk(scores, keep, dim=1).indices.expand(-1, -1, h.shape[2])
        return torch.gather(h * scores, 1, idx)


class HeterogeneousPath(nn.Module):
    """One of the two parallel graph paths: HS-GAL -> pooling -> residual HS-GAL."""

    def __init__(self, d_in: int, d_out: int, ratio: float, temperature: float):
        super().__init__()
        self.master = nn.Parameter(torch.randn(1, 1, d_in))
        self.gat1 = HeterogeneousGraphAttention(d_in, d_out, temperature)
        self.gat2 = HeterogeneousGraphAttention(d_out, d_out, temperature)
        self.pool_t, self.pool_s = GraphPool(d_out, ratio), GraphPool(d_out, ratio)

    def forward(self, t, s):
        t, s, m = self.gat1(t, s, self.master.expand(t.shape[0], -1, -1))
        t, s = self.pool_t(t), self.pool_s(s)
        dt, ds, dm = self.gat2(t, s, m)
        return t + dt, s + ds, m + dm


@dataclass
class AASISTConfig:
    name: str
    proj_dim: int = 128
    graph_dim: int = 64
    readout_dim: int = 32
    pool_ratio: float = 0.5
    readout_dropout: float = 0.0


class AASISTBackend(nn.Module):
    requires_fixed_length = True

    def __init__(self, cfg: AASISTConfig, input_dim: int):
        super().__init__()
        c = 64
        n_freq = cfg.proj_dim // 3
        self.project = nn.Linear(input_dim, cfg.proj_dim)
        self.input_norm = nn.LayerNorm(n_freq)
        widths = [(1, 32), (32, 32), (32, 64), (64, 64), (64, 64), (64, 64)]
        self.blocks = nn.ModuleList(ResidualBlock(a, b) for a, b in widths)
        self.map_norm = ChannelNorm(c)
        self.attention = nn.Sequential(nn.Conv2d(c, 128, 1), nn.SELU(), ChannelNorm(128), nn.Conv2d(128, c, 1))
        self.pos_s = nn.Parameter(torch.randn(1, n_freq, c))
        self.gat_s, self.gat_t = GraphAttention(c, cfg.graph_dim, 2.0), GraphAttention(c, cfg.graph_dim, 2.0)
        self.pool_s, self.pool_t = (GraphPool(cfg.graph_dim, cfg.pool_ratio) for _ in range(2))
        self.paths = nn.ModuleList(
            HeterogeneousPath(cfg.graph_dim, cfg.readout_dim, cfg.pool_ratio, 100.0) for _ in range(2))
        self.way_drop, self.readout_drop = nn.Dropout(0.2), nn.Dropout(cfg.readout_dropout)
        self.output_dim = 5 * cfg.readout_dim

    def forward(self, feats: FrameFeatures, trace: dict | None = None) -> torch.Tensor:
        def note(name, x):
            if trace is not None:
                trace[name] = list(x.shape)

        if not bool((feats.lengths == feats.x.shape[1]).all()):
            raise BackendError("the AASIST graph path has no padding mask: every clip in the batch must fill "
                               "the fixed segment (data.short_clip=repeat)")
        x = self.project(feats.x)
        note("projection [N,T,P]", x)
        x = x.transpose(1, 2).unsqueeze(1)
        note("map [N,1,P,T]", x)
        x = F.max_pool2d(x, 3)
        note("pooled map [N,1,F,T']", x)
        x = F.selu(self.input_norm(x.transpose(2, 3)).transpose(2, 3))
        for i, block in enumerate(self.blocks, 1):
            x = block(x)
            note(f"residual block {i}", x)
        x = F.selu(self.map_norm(x))
        w = self.attention(x)
        e_s = (x * torch.softmax(w, dim=-1)).sum(-1).transpose(1, 2) + self.pos_s
        e_t = (x * torch.softmax(w, dim=-2)).sum(-2).transpose(1, 2)
        note("spectral nodes", e_s)
        note("temporal nodes", e_t)
        s, t = self.pool_s(self.gat_s(e_s)), self.pool_t(self.gat_t(e_t))
        note("pooled spectral nodes", s)
        note("pooled temporal nodes", t)
        (t1, s1, m1), (t2, s2, m2) = (path(t, s) for path in self.paths)
        note("path output temporal", t1)
        note("path output spectral", s1)
        d = self.way_drop
        t, s, m = torch.maximum(d(t1), d(t2)), torch.maximum(d(s1), d(s2)), torch.maximum(d(m1), d(m2))
        h = torch.cat([t.abs().amax(1), t.mean(1), s.abs().amax(1), s.mean(1), m.squeeze(1)], 1)
        note("h", h)
        return self.readout_drop(h)


# ------------------------------------------------------------------ mean/std control
@dataclass
class MeanStdConfig:
    name: str
    proj_dim: int = 128


class MeanStdBackend(nn.Module):
    requires_fixed_length = False

    def __init__(self, cfg: MeanStdConfig, input_dim: int):
        super().__init__()
        self.project = nn.Sequential(nn.LayerNorm(input_dim), nn.Linear(input_dim, cfg.proj_dim), nn.GELU())
        self.output_dim = 2 * cfg.proj_dim

    def forward(self, feats: FrameFeatures, trace: dict | None = None) -> torch.Tensor:
        x = self.project(feats.x)
        m = feats.mask().unsqueeze(-1).to(x.dtype)
        n = m.sum(1)
        mean = (x * m).sum(1) / n
        var = ((x - mean.unsqueeze(1)).square() * m).sum(1) / n
        h = torch.cat([mean, torch.sqrt(var + 1e-6)], 1)
        if trace is not None:
            trace["projection [N,T,P]"], trace["h"] = list(x.shape), list(h.shape)
        return h


BACKENDS = {"aasist": (AASISTConfig, AASISTBackend), "meanstd": (MeanStdConfig, MeanStdBackend)}
