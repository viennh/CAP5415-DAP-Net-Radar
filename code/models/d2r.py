"""DAP-Net D2R (Dual-space Doppler Reparameterization) in front of PointMLP: stage B2.

Vectorised port of references/DAP-Net/models/MMWave_SF_learn.py::DopplerUpsampler
(which loops over every (clip, frame) in Python) plus DAP-Net's fast-point
embedding and FiLM (models/pointmlp_dap.py). Same computation and defaults:

DGR / DSQ   |Doppler| per point, soft rank threshold at a learnable quantile q
            (init 0.3, sigma = 0.06 P), fast prob = sigmoid((|d| - tau) / 0.5),
            straight-through mask (hard forward, soft gradient -> q is trained)
DGR / TMPD  fast points (masked) duplicated x fast_scale (5), slow points kept,
            filled to max_point (1024) by sampling raw points proportionally to
            fast prob, then shuffled. Masked-out slots are zero rows, as in DAP-Net.
MFR         fast points (sorted by |d|, padded with the fastest) -> Linear-ReLU-Linear
            -> mean -> c; FiLM: x' = gamma(c) * x + beta(c), init gamma = 1, beta = 0.

Difference from DAP-Net: Doppler is read from the canonical channel 3, which is the
true Doppler for every dataset (UniMM-HAR stores MM-Fi intensity there), and point
features may include Doppler/intensity (in_ch = 5) while grouping uses xyz only.
Edge case: a frame with no point above tau keeps a fixed-size merged set (DAP-Net
shrinks it), so it gets fewer fill samples and more zero rows.

fill="sample" (B2 v2, 2026-11-19): DAP-Net's output is unusable on our clips. Frames hold
~23 unique points (P = 64 after resampling), so 1024 slots per frame are ~44x copies plus
~29 % zero rows, and 99.7 % of PointMLP's first-stage kNN groups (k = 24) are identical
copies of their anchor (no local geometry). "sample" draws the output slots from live
(fast-duplicated or slow) points only, with no zero rows; use it with points = 64 so the
clip has the same N = T x 64 as B0.

gate="shuffle" (control, 2026-11-27): the gating score of each point is the |Doppler| of a random
other point in the same frame (per-frame permutation, redrawn every forward pass). The score
distribution, ties and fast fraction are unchanged, but which points count as fast is no longer
tied to their motion. Doppler stays in the point features. Gain(doppler) - gain(shuffle) is the
part of D2R that needs Doppler guidance; the rest is re-weighted resampling + FiLM capacity.

film=False / resample=False (ablation, 2026-11-28; batch 4 showed shuffle ~ D2R): split the rest.
film=False keeps the re-drawn slots but feeds the PointMLP embedding unmodulated (no fast-point
branch); resample=False feeds the original frame points (T x P, as B0) and keeps FiLM from the
fast points. The upsampler still runs either way, so q and fast_frac are logged as before.
"""

import math

import torch
import torch.nn as nn

from .pointmlp import PointMLP


class DopplerUpsampler(nn.Module):
    def __init__(self, doppler_idx=3, init_quantile=0.3, fast_scale=5, max_point=1024, temperature=0.5,
                 rank_sigma_frac=0.06, shuffle=True, fill="zeros", gate="doppler"):
        super().__init__()
        assert fill in ("zeros", "sample"), fill
        assert gate in ("doppler", "shuffle"), gate
        self.fill, self.gate = fill, gate
        self.doppler_idx, self.fast_scale, self.max_point = doppler_idx, fast_scale, max_point
        self.temperature, self.rank_sigma_frac, self.shuffle = temperature, rank_sigma_frac, shuffle
        self.logit_q = nn.Parameter(torch.tensor(math.log(init_quantile / (1 - init_quantile))))

    def quantile(self):
        return torch.sigmoid(self.logit_q)

    def threshold(self, d):
        """Soft quantile of |Doppler| per frame. d: [N, P] -> tau [N]."""
        P = d.shape[1]
        sigma = max(1.0, P * self.rank_sigma_frac)
        ranks = torch.arange(P, device=d.device, dtype=d.dtype)
        w = torch.softmax(-((ranks - self.quantile() * (P - 1)) ** 2) / (2 * sigma ** 2), dim=0)
        return (torch.sort(d, dim=1).values * w).sum(1)

    def forward(self, x):
        """x [B, T, P, C] -> (out [B, T, max_point, C], fast [B, T, F, C], info)."""
        B, T, P, C = x.shape
        xf = x.reshape(B * T, P, C)
        d = xf[..., self.doppler_idx].abs()                                   # [N, P]
        empty = d.sum(1) == 0
        if self.gate == "shuffle":  # same per-frame score distribution, random assignment to points
            perm = torch.rand(d.shape, device=d.device).argsort(1)
            d = torch.gather(d, 1, perm)
        tau = self.threshold(d)
        prob = torch.sigmoid((d - tau[:, None]) / (self.temperature + 1e-12))
        hard = d > tau[:, None]
        mask = (hard.to(x.dtype) - prob).detach() + prob                      # straight-through
        fast_pts, slow_pts = xf * mask[..., None], xf * (1 - mask)[..., None]
        n_fast = hard.sum(1)
        top = d.argmax(1)
        fs = self.fast_scale
        dup = fast_pts.repeat_interleave(fs, dim=1)                            # [N, P*fs, C]
        if (n_fast == 0).any():  # no point above tau: the fastest raw point, fs times
            alt = torch.zeros_like(dup)
            alt[:, :fs] = xf[torch.arange(len(xf)), top].unsqueeze(1)
            dup = torch.where((n_fast == 0)[:, None, None], alt, dup)
        merged = torch.cat([dup, slow_pts], dim=1)                             # [N, P*(fs+1), C]
        M = merged.shape[1]
        if self.fill == "sample":
            # Zero-free variant: draw max_point slots from the live rows of `merged` only
            # (fast copies where hard, slow points where not), so no masked-out zero rows reach
            # PointMLP. Gathering from `merged` keeps the straight-through gradient to q.
            alive = torch.cat([hard.repeat_interleave(fs, dim=1), ~hard], dim=1)
            if (n_fast == 0).any():
                alive[:, :fs] |= (n_fast == 0)[:, None]                       # the fastest-point copies
            keys = torch.rand(len(xf), M, device=x.device).masked_fill(~alive, -1.0)
            k = min(self.max_point, M)
            tk = keys.topk(k, dim=1)
            idx = tk.indices
            short = tk.values < 0                                             # fewer live rows than slots
            if k < self.max_point or short.any():
                extra = torch.multinomial(alive.float() + 1e-12, self.max_point, replacement=True)
                idx = torch.cat([idx, extra[:, k:]], 1) if k < self.max_point else idx
                short = torch.cat([short, torch.zeros_like(extra[:, k:], dtype=torch.bool)], 1)
                idx = torch.where(short, extra, idx)
            final = torch.gather(merged, 1, idx[..., None].expand(-1, -1, C))
        elif M >= self.max_point:
            keep = torch.rand(len(xf), M, device=x.device).argsort(1)[:, : self.max_point]
            final = torch.gather(merged, 1, keep[..., None].expand(-1, -1, C))
        else:
            fill_idx = torch.multinomial(prob.detach() + 1e-12, self.max_point - M, replacement=True)
            fill = torch.gather(xf, 1, fill_idx[..., None].expand(-1, -1, C))
            final = torch.cat([merged, fill], dim=1)
        if self.shuffle:
            perm = torch.rand(len(xf), self.max_point, device=x.device).argsort(1)
            final = torch.gather(final, 1, perm[..., None].expand(-1, -1, C))
        final = final.masked_fill(empty[:, None, None], 0.0)

        # fast-point set for MFR: fast points by descending |d|, padded with the first one
        F_ = max(int(n_fast.max().item()), 1)
        order = d.masked_fill(~hard, float("-inf")).argsort(1, descending=True)[:, :F_]
        first = torch.where(n_fast > 0, order[:, 0], top)
        slot = torch.arange(F_, device=x.device)[None]
        idx = torch.where(slot < n_fast[:, None], order, first[:, None])
        fast = torch.gather(xf, 1, idx[..., None].expand(-1, -1, C))
        info = dict(q=self.quantile().item(), fast_frac=(n_fast.float() / P).mean().item())
        return final.reshape(B, T, self.max_point, C), fast.reshape(B, T, F_, C), info


class FiLM(nn.Module):
    """DAP-Net FiLM: gamma/beta MLPs (Linear-LN-GELU x2, Linear), init gamma=1, beta=0."""

    def __init__(self, dim, cond_dim):
        super().__init__()
        h = 2 * cond_dim

        def mlp():
            return nn.Sequential(nn.Linear(cond_dim, h), nn.LayerNorm(h), nn.GELU(),
                                 nn.Linear(h, h), nn.LayerNorm(h), nn.GELU(), nn.Linear(h, dim))
        self.gamma, self.beta = mlp(), mlp()
        nn.init.zeros_(self.gamma[-1].weight)
        nn.init.ones_(self.gamma[-1].bias)
        nn.init.zeros_(self.beta[-1].weight)
        nn.init.zeros_(self.beta[-1].bias)

    def forward(self, x, c):  # x [B, D, N], c [B, cond_dim]
        return self.gamma(c).unsqueeze(-1) * x + self.beta(c).unsqueeze(-1)


class D2RPointMLP(nn.Module):
    """Clip [B, T, P, 5] -> D2R (DGR + MFR) -> PointMLP -> dict(emb, logits, info)."""

    def __init__(self, in_ch=5, num_classes=40, points=1024, fast_scale=5, quantile=0.3, embed=64,
                 first_anchors=512, doppler_idx=3, fill="zeros", gate="doppler", film=True, resample=True):
        super().__init__()
        self.in_ch, self.use_film, self.resample = in_ch, film, resample
        self.upsampler = DopplerUpsampler(doppler_idx, quantile, fast_scale, points, fill=fill, gate=gate)
        self.backbone = PointMLP(in_ch=in_ch, num_classes=num_classes, embed=embed, first_anchors=first_anchors)
        self.fast_embedding = nn.Sequential(nn.Linear(in_ch, embed), nn.ReLU(inplace=True), nn.Linear(embed, embed))
        self.film = FiLM(embed, embed)

    def forward(self, clip):
        out, fast, info = self.upsampler(clip)
        if not self.resample:
            out = clip                                                         # original points, as B0
        B, T, M, C = out.shape
        pts = out.reshape(B, T * M, C)
        h = self.backbone.embedding(pts[..., : self.in_ch].transpose(1, 2))   # [B, embed, T*M]
        if self.use_film:
            c = self.fast_embedding(fast[..., : self.in_ch].reshape(B, -1, self.in_ch)).mean(1)
            h = self.film(h, c)
        res = self.backbone.forward_features(pts[..., :3], h)
        res["info"] = info
        return res
