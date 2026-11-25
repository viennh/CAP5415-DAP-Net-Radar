"""Metric-learning losses."""

import torch
import torch.nn.functional as F


def batch_hard_triplet(emb, ids, actions=None, margin=0.3, positives="cross", normalize=True):
    """Batch-hard triplet loss (Hermans et al. 2017).

    For each anchor: hardest positive (farthest same-identity clip) and hardest
    negative (closest other-identity clip); loss = mean(relu(d+ - d- + margin)).
    positives="cross": hardest positive is taken among same-identity clips of a
    *different activity* (falls back to any same-identity clip when the anchor's
    identity has no other activity in the batch), so the loss rewards matching a
    person across activities.

    Returns (loss, stats) with stats = dict(active=fraction of anchors with
    positive loss, d_pos, d_neg means).
    """
    if normalize:
        emb = F.normalize(emb, dim=1)
    d = torch.cdist(emb, emb)
    same = ids[:, None] == ids[None, :]
    eye = torch.eye(len(ids), dtype=torch.bool, device=emb.device)
    pos = same & ~eye
    if positives == "cross" and actions is not None:
        cross = pos & (actions[:, None] != actions[None, :])
        has_cross = cross.any(1, keepdim=True)
        pos = torch.where(has_cross, cross, pos)
    neg = ~same
    valid = pos.any(1) & neg.any(1)
    if not valid.any():
        zero = emb.sum() * 0
        return zero, dict(active=0.0, d_pos=float("nan"), d_neg=float("nan"))
    d_pos = d.masked_fill(~pos, float("-inf")).max(1).values
    d_neg = d.masked_fill(~neg, float("inf")).min(1).values
    per = F.relu(d_pos - d_neg + margin)[valid]
    return per.mean(), dict(active=(per > 0).float().mean().item(),
                            d_pos=d_pos[valid].mean().item(), d_neg=d_neg[valid].mean().item())
