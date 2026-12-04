"""DisenQ-inspired query disentanglement on radar tokens (stage B4).

DisenQ (Azad & Rawat, ICCV 2025) gives separate learnable query sets for biometrics,
motion and non-biometrics to a Q-Former: within each layer every set runs
self-attention on itself only (shared weights, so sets never mix), then
cross-attention to the visual tokens. The text supervision has no radar
counterpart and is dropped. Here the tokens are PointMLP's last-stage anchors
(64 x 1024-d plus an xyz positional encoding).

Outputs (pooled over each set's queries):
    f_id   identity feature      -> identity classifier + triplet; used for retrieval
    f_mot  motion feature        -> activity classifier
    f_nui  nuisance feature      -> optional (B6): room/session classifier and
                                    orthogonality to f_id (DisenQ's L_orth)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class QueryLayer(nn.Module):
    def __init__(self, d, heads, dropout):
        super().__init__()
        self.ln_sa, self.ln_ca, self.ln_kv, self.ln_ff = (nn.LayerNorm(d) for _ in range(4))
        self.sa = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.ca = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(4 * d, d))

    def forward(self, q, kv, n_sets):
        """q [B, n_sets * nq, d], kv [B, S, d]."""
        B, L, d = q.shape
        qs = self.ln_sa(q).reshape(B * n_sets, L // n_sets, d)  # self-attention within each set only
        q = q + self.sa(qs, qs, qs, need_weights=False)[0].reshape(B, L, d)
        kv = self.ln_kv(kv)
        q = q + self.ca(self.ln_ca(q), kv, kv, need_weights=False)[0]  # per query: sets stay independent
        return q + self.ff(self.ln_ff(q))


class QueryDisentangler(nn.Module):
    """Wraps a backbone (PointMLP or D2RPointMLP) that returns tokens/token_xyz."""

    def __init__(self, backbone, n_ids, n_actions, n_envs=0, token_dim=1024, d=256, n_queries=8, layers=2,
                 heads=8, dropout=0.1, nuisance=False):
        super().__init__()
        self.backbone = backbone
        self.sets = ["id", "mot"] + (["nui"] if nuisance else [])
        self.queries = nn.ParameterDict({s: nn.Parameter(torch.randn(n_queries, d) * 0.02) for s in self.sets})
        self.tok_proj = nn.Linear(token_dim, d)
        self.pos = nn.Sequential(nn.Linear(3, d), nn.GELU(), nn.Linear(d, d))
        self.layers = nn.ModuleList([QueryLayer(d, heads, dropout) for _ in range(layers)])
        self.ln = nn.LayerNorm(d)
        self.n_queries, self.out_dim = n_queries, d
        self.id_head = nn.Sequential(nn.BatchNorm1d(d), nn.Linear(d, n_ids))
        self.act_head = nn.Sequential(nn.BatchNorm1d(d), nn.Linear(d, n_actions)) if n_actions else None
        self.env_head = nn.Sequential(nn.BatchNorm1d(d), nn.Linear(d, n_envs)) if nuisance and n_envs else None
        self.adv_head, self.adv_lambda = None, 1.0

    def add_adversary(self, n_actions, lam=1.0):
        """E4.1: an activity classifier on f_id behind a gradient-reversal layer. The head learns to
        read activity from f_id; the reversed gradient pushes f_id to hide it."""
        d = self.out_dim
        self.adv_head = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, n_actions))
        self.adv_lambda = lam
        return self

    @property
    def upsampler(self):  # D2R quantile logging
        return getattr(self.backbone, "upsampler", None)

    def forward(self, *inputs):
        base = self.backbone(*inputs)
        kv = self.tok_proj(base["tokens"]) + self.pos(base["token_xyz"])
        B = kv.shape[0]
        q = torch.cat([self.queries[s] for s in self.sets]).unsqueeze(0).expand(B, -1, -1)
        for layer in self.layers:
            q = layer(q, kv, len(self.sets))
        q = self.ln(q).reshape(B, len(self.sets), self.n_queries, -1).mean(2)  # pool each set
        f = {s: q[:, i] for i, s in enumerate(self.sets)}
        out = dict(emb=f["id"], logits=self.id_head(f["id"]), f_mot=f["mot"], info=base.get("info", {}))
        for k in ("part_embed", "part_logits", "aux_loss"):  # backbone objectives (LidarGait++, HDNet)
            if k in base:
                out[k] = base[k]
        if "part_embed" in base:  # E4.4: the backbone's own embedding, scored as a diagnostic scope
            out["emb_backbone"] = base["emb"]
        if self.adv_head is not None:  # E4.1: activity predicted from f_id through gradient reversal
            out["adv_logits"] = self.adv_head(GradReverse.apply(f["id"], self.adv_lambda))
        if self.act_head is not None:
            out["act_logits"] = self.act_head(f["mot"])
        if "nui" in f:
            out["f_nui"] = f["nui"]
            if self.env_head is not None:
                out["env_logits"] = self.env_head(f["nui"])
        return out


class GradReverse(torch.autograd.Function):
    """Identity forward, -lambda x gradient backward (Ganin & Lempitsky, 2015)."""

    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.lam * g, None


def orthogonality(f_a, f_b):
    """DisenQ L_orth = ||F_a^T F_b||_F on L2-normalised, batch-centred features."""
    a = F.normalize(f_a - f_a.mean(0), dim=1)
    b = F.normalize(f_b - f_b.mean(0), dim=1)
    return (a.t() @ b).pow(2).sum().sqrt() / len(a)
