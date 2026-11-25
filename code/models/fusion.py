"""DisenQ adaptive similarity fusion (stage B5).

DisenQ (Azad & Rawat, ICCV 2025, Eq. 8): Sim(A, B) = a1 Sim_b + a2 Sim_m, where
(a1, a2) come from a lightweight MLP with ReLU and softmax applied to the
concatenated biometric and motion cosine similarities. Matching can then lean on
motion when it is informative and on identity otherwise.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SimilarityFusion(nn.Module):
    def __init__(self, hidden=16):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(2, hidden), nn.ReLU(inplace=True), nn.Linear(hidden, 2))
        nn.init.zeros_(self.mlp[-1].weight)  # start from equal weights (alpha = 0.5, 0.5)
        nn.init.zeros_(self.mlp[-1].bias)
        self.scale = nn.Parameter(torch.tensor(10.0))  # verification logit = scale * s + bias
        self.bias = nn.Parameter(torch.tensor(-5.0))

    def forward(self, cos_id, cos_mot):
        """cos_* [...]: pairwise cosine similarities -> (fused s [...], alpha [..., 2])."""
        alpha = torch.softmax(self.mlp(torch.stack([cos_id, cos_mot], dim=-1)), dim=-1)
        return alpha[..., 0] * cos_id + alpha[..., 1] * cos_mot, alpha

    def pair_loss(self, f_id, f_mot, ids):
        """Balanced same/different-identity BCE on all off-diagonal pairs of a batch.
        Inputs should be detached so only the fusion MLP is trained."""
        zi, zm = F.normalize(f_id, dim=1), F.normalize(f_mot, dim=1)
        s, alpha = self(zi @ zi.t(), zm @ zm.t())
        same = (ids[:, None] == ids[None, :]).float()
        off = ~torch.eye(len(ids), dtype=torch.bool, device=ids.device)
        pos, neg = same.bool() & off, (~same.bool()) & off
        if not pos.any() or not neg.any():
            return s.sum() * 0, alpha[off].mean(0)
        logit = self.scale * s + self.bias
        w = torch.where(pos, 0.5 / pos.sum(), 0.5 / neg.sum()) * off  # equal weight to both classes
        return (F.binary_cross_entropy_with_logits(logit, same, reduction="none") * w).sum(), alpha[off].mean(0)

    @torch.no_grad()
    def similarity(self, P, G, d, chunk=1024):
        """Fused similarity for concatenated [L2(f_id) ; L2(f_mot)] vectors (numpy or
        torch, [Q, 2d] and [N, 2d]) -> numpy [Q, N]."""
        P, G = torch.as_tensor(P, dtype=torch.float32), torch.as_tensor(G, dtype=torch.float32)
        dev = next(self.parameters()).device
        G = G.to(dev)
        out = []
        for i in range(0, len(P), chunk):
            p = P[i:i + chunk].to(dev)
            s, _ = self(p[:, :d] @ G[:, :d].t(), p[:, d:] @ G[:, d:].t())
            out.append(s.cpu())
        return torch.cat(out).numpy()
