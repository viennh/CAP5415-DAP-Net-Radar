"""PointMLP (Ma et al., ICLR 2022) as configured in DAP-Net's pointMLP_DAP, without D2R.

Pure PyTorch; uses pointnet2_ops' CUDA farthest point sampling when installed,
otherwise a batched torch FPS (works on CUDA, MPS and CPU).

Input: xyz [B, N, 3] (grouping coordinates) and feats [B, N, C] (point features).
Output: dict(emb=[B, 1024] global feature, logits=[B, num_classes]).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

try:  # optional CUDA kernel used by DAP-Net
    from pointnet2_ops import pointnet2_utils
except Exception:  # pragma: no cover
    pointnet2_utils = None


def farthest_point_sample(xyz, m):
    """xyz [B, N, 3] -> indices [B, m]. Starts at index 0 like pointnet2_ops."""
    if pointnet2_utils is not None and xyz.is_cuda:
        return pointnet2_utils.furthest_point_sample(xyz.contiguous(), m).long()
    B, N, _ = xyz.shape
    idx = torch.zeros(B, m, dtype=torch.long, device=xyz.device)
    dist = torch.full((B, N), float("inf"), device=xyz.device)
    far = torch.zeros(B, dtype=torch.long, device=xyz.device)
    bidx = torch.arange(B, device=xyz.device)
    for i in range(m):
        idx[:, i] = far
        c = xyz[bidx, far].unsqueeze(1)
        dist = torch.minimum(dist, ((xyz - c) ** 2).sum(-1))
        far = dist.argmax(-1)
    return idx


def index_points(x, idx):
    """x [B, N, C], idx [B, ...] -> [B, ..., C]."""
    B = x.shape[0]
    flat = idx.reshape(B, -1)
    out = torch.gather(x, 1, flat.unsqueeze(-1).expand(-1, -1, x.shape[-1]))
    return out.reshape(*idx.shape, x.shape[-1])


def knn(k, xyz, query, max_elems=2 ** 26):
    """k nearest neighbours of query [B, S, 3] in xyz [B, N, 3] -> [B, S, k].
    Chunked over the batch so the [B, S, N] distance matrix stays under max_elems
    (D2R inputs have N = 32 x 1024 points per clip)."""
    B, S, N = query.shape[0], query.shape[1], xyz.shape[1]
    step = max(1, max_elems // max(S * N, 1))
    return torch.cat([torch.cdist(query[i:i + step], xyz[i:i + step]).topk(k, dim=-1, largest=False).indices
                      for i in range(0, B, step)])


class LocalGrouper(nn.Module):
    """FPS anchors + kNN groups + geometric affine normalisation (anchor mode)."""

    def __init__(self, channel, groups, k):
        super().__init__()
        self.groups, self.k = groups, k
        self.alpha = nn.Parameter(torch.ones(1, 1, 1, channel))
        self.beta = nn.Parameter(torch.zeros(1, 1, 1, channel))

    def forward(self, xyz, feats):
        B = xyz.shape[0]
        fps_idx = farthest_point_sample(xyz, self.groups)
        new_xyz, new_feats = index_points(xyz, fps_idx), index_points(feats, fps_idx)
        k = min(self.k, xyz.shape[1])
        grouped = index_points(feats, knn(k, xyz, new_xyz))               # [B, S, k, C]
        diff = grouped - new_feats.unsqueeze(2)
        std = diff.reshape(B, -1).std(dim=-1).view(B, 1, 1, 1)
        grouped = self.alpha * diff / (std + 1e-5) + self.beta
        out = torch.cat([grouped, new_feats.unsqueeze(2).expand(-1, -1, k, -1)], dim=-1)
        return new_xyz, out                                                # [B, S, k, 2C]


class ConvBNReLU1D(nn.Sequential):
    def __init__(self, cin, cout):
        super().__init__(nn.Conv1d(cin, cout, 1, bias=False), nn.BatchNorm1d(cout), nn.ReLU(inplace=True))


class ResBlock1D(nn.Module):
    def __init__(self, c, expansion=1.0):
        super().__init__()
        h = int(c * expansion)
        self.net = nn.Sequential(nn.Conv1d(c, h, 1, bias=False), nn.BatchNorm1d(h), nn.ReLU(inplace=True),
                                 nn.Conv1d(h, c, 1, bias=False), nn.BatchNorm1d(c))

    def forward(self, x):
        return F.relu(self.net(x) + x)


class PreExtraction(nn.Module):
    """[B, S, k, C] -> per-group residual MLP -> max over k -> [B, Cout, S]."""

    def __init__(self, cin, cout, blocks, expansion):
        super().__init__()
        self.transfer = ConvBNReLU1D(cin, cout)
        self.blocks = nn.Sequential(*[ResBlock1D(cout, expansion) for _ in range(blocks)])

    def forward(self, x):
        B, S, k, C = x.shape
        x = x.permute(0, 1, 3, 2).reshape(B * S, C, k)
        x = self.blocks(self.transfer(x)).max(dim=-1).values
        return x.reshape(B, S, -1).permute(0, 2, 1)


class PointMLP(nn.Module):
    def __init__(self, in_ch=5, num_classes=40, embed=64, first_anchors=512, k=24,
                 dim_expansion=(2, 2, 2, 2), pre_blocks=(2, 2, 2, 2), pos_blocks=(2, 2, 2, 2),
                 res_expansion=1.0, dropout=0.5):
        super().__init__()
        self.embedding = ConvBNReLU1D(in_ch, embed)
        self.groupers, self.pre, self.pos = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        c, anchors = embed, first_anchors
        for i in range(len(dim_expansion)):
            cout = c * dim_expansion[i]
            self.groupers.append(LocalGrouper(c, anchors, k))
            self.pre.append(PreExtraction(2 * c, cout, pre_blocks[i], res_expansion))
            self.pos.append(nn.Sequential(*[ResBlock1D(cout, res_expansion) for _ in range(pos_blocks[i])]))
            c, anchors = cout, max(anchors // 2, 1)
        self.out_dim = c
        self.classifier = nn.Sequential(
            nn.Linear(c, 512), nn.BatchNorm1d(512), nn.ReLU(inplace=True), nn.Dropout(dropout),
            nn.Linear(512, 256), nn.BatchNorm1d(256), nn.ReLU(inplace=True), nn.Dropout(dropout),
            nn.Linear(256, num_classes))

    def forward(self, xyz, feats):
        return self.forward_features(xyz, self.embedding(feats.transpose(1, 2)))

    def forward_features(self, xyz, x):
        """xyz [B, N, 3], x = embedded point features [B, embed, N] (lets D2R insert FiLM)."""
        for grouper, pre, pos in zip(self.groupers, self.pre, self.pos):
            xyz, g = grouper(xyz, x.transpose(1, 2))
            x = pos(pre(g))                                                # [B, C, S]
        emb = x.max(dim=-1).values                                         # [B, 1024]
        # tokens = last-stage anchor features and positions, for query heads (B4)
        return dict(emb=emb, logits=self.classifier(emb), tokens=x.transpose(1, 2), token_xyz=xyz)
