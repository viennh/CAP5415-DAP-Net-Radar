"""Task heads on the shared clip feature."""

import torch.nn as nn


class ActivityHead(nn.Module):
    """B3 (ABNet-inspired joint activity-identity learning): activity classifier on
    the shared 1024-d clip feature. Returns (hidden [B, hidden], logits [B, n]).
    The hidden feature is ABNet's activity feature F_Ac, usable as an activity prior
    concatenated with the identity embedding at test time."""

    def __init__(self, in_dim, n_classes, hidden=512, dropout=0.5):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(in_dim, hidden), nn.BatchNorm1d(hidden), nn.ReLU(inplace=True))
        self.cls = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, n_classes))

    def forward(self, f):
        h = self.proj(f)
        return h, self.cls(h)
