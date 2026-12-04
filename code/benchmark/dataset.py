"""Torch Dataset over built benchmark tensors, and a cross-activity P x K sampler.

    ds = RadarClips("Data/processed/dap_bionet", "mmfi", split["train"], mode="pad",
                    norm="biometric", augment=True)
    loader = DataLoader(ds, batch_sampler=PKSampler(ds.subject_idx, ds.action_idx, P=16, K=4))

Normalisation (applied per clip, on valid frames only):
    biometric  subtract the horizontal (lateral, range) centroid; keep height and
               metric scale; Doppler / dataset p99.9 |v|; intensity log1p / p99
    dapnet     DAP-Net clip_normalize: centroid + p99 radius, Doppler / clip
               p99 |v|, log1p intensity / clip p99 (removes size and speed)
    raw        unchanged
"""

import json
import os

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, Sampler


def normalise(x, valid, mode, scales):
    """x: [T, P, 5] float32 numpy (copied), valid: [T] bool."""
    x = x.copy()
    v = x[valid]  # [Tv, P, 5]
    if mode == "raw" or not valid.any():
        return x
    if mode == "biometric":
        c = v[..., :2].reshape(-1, 2).mean(0)
        x[valid, :, :2] -= c
        x[valid, :, 3] /= max(scales["doppler_abs_p999"], 1e-6)
        x[valid, :, 4] = np.log1p(np.clip(x[valid, :, 4], 0, None)) / max(scales["intensity_log1p_p99"], 1e-6)
        return x
    if mode == "dapnet":
        xyz = v[..., :3].reshape(-1, 3)
        c = xyz.mean(0)
        r = max(np.quantile(np.linalg.norm(xyz - c, axis=1), .99), 1e-6)
        vs = max(np.quantile(np.abs(v[..., 3]), .99), 1e-6)
        li = np.log1p(np.clip(v[..., 4], 0, None))
        x[valid, :, :3] = (x[valid, :, :3] - c) / r
        x[valid, :, 3] /= vs
        x[valid, :, 4] = np.log1p(np.clip(x[valid, :, 4], 0, None)) / max(np.quantile(li, .99), 1e-6)
        return x
    raise ValueError(mode)


def augment_clip(x, valid, rng, max_rot_deg=10.0, jitter=0.05, drop=0.1):
    """Biometric-safe augmentation: small rotation about the vertical axis,
    floor-plane translation, point dropout (replaced by duplicates). No scaling:
    height and speed carry identity."""
    x = x.copy()
    a = np.deg2rad(rng.uniform(-max_rot_deg, max_rot_deg))
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]], np.float32)
    x[valid, :, :2] = x[valid, :, :2] @ R.T + rng.uniform(-jitter, jitter, 2).astype(np.float32)
    if drop > 0:
        t, p = x.shape[:2]
        for k in np.flatnonzero(valid):
            d = rng.random(p) < drop
            if d.any() and (~d).any():
                x[k, d] = x[k, rng.choice(np.flatnonzero(~d), d.sum())]
    return x


POINT_AUGS = ("none", "redraw", "dup", "drop")


def point_augment(x, valid, rng, kind, p=0.3, fast_scale=5):
    """E4.3: point-level augmentations of the training clip, per valid frame (train time only).
    Frames hold ~23 unique points in 64 slots (resampled), so every variant only re-weights or
    removes real points; none adds new coordinates.
      redraw  re-draw all P slots uniformly with replacement from the frame's unique points
              (the part of D2R that carries its gain: random re-drawing, without Doppler)
      dup     plain random duplication: a random share p of the unique points is copied
              fast_scale times, then P slots are drawn from the merged set (D2R's DGR with a
              random gate, no Doppler, no FiLM)
      drop    dropout only: a share p of the slots is replaced by copies of the remaining ones
    """
    if kind == "none":
        return x
    x = x.copy()
    t, P = x.shape[:2]
    for k in np.flatnonzero(valid):
        if kind == "drop":
            d = rng.random(P) < p
            if d.any() and (~d).any():
                x[k, d] = x[k, rng.choice(np.flatnonzero(~d), d.sum())]
            continue
        uniq = np.unique(x[k], axis=0)
        if len(uniq) < 2:
            continue
        if kind == "redraw":
            x[k] = uniq[rng.integers(0, len(uniq), P)]
        elif kind == "dup":
            fast = rng.random(len(uniq)) < p
            pool = np.concatenate([np.repeat(uniq[fast], fast_scale, 0), uniq[~fast]])
            x[k] = pool[rng.integers(0, len(pool), P)]
        else:
            raise ValueError(kind)
    return x


class RadarClips(Dataset):
    def __init__(self, processed, dataset, sample_ids, mode="pad", norm="biometric", augment=False,
                 T=32, P=64, seed=0, point_aug="none", point_aug_p=0.3, tta="none", tta_p=0.3):
        """tta (E4.3, test-time augmentation): applies point_augment(kind=tta) to every clip with
        augment=False too, from an RNG keyed by (tta_seed, index), so a pass is reproducible whatever
        the worker count; set .tta_seed before each pass (train.train_id.embed does, per draw)."""
        d = os.path.join(processed, dataset)
        man = pd.read_csv(os.path.join(d, "manifest.csv")).set_index("sample_id", drop=False)
        with open(os.path.join(d, "build_info.json")) as f:
            self.info = json.load(f)
        self.man = man.loc[list(sample_ids)].reset_index(drop=True)
        z = np.load(os.path.join(d, f"T{T}P{P}.npz"))
        idx = self.man["index"].values
        self.points, self.valid = z[f"points_{mode}"][idx], z[f"valid_{mode}"][idx]
        self.norm, self.augment, self.rng = norm, augment, np.random.default_rng(seed)
        assert point_aug in POINT_AUGS, point_aug
        self.point_aug, self.point_aug_p = point_aug, point_aug_p
        assert tta in POINT_AUGS, tta
        self.tta, self.tta_p, self.tta_seed = tta, tta_p, 0
        self.subjects = sorted(self.man.subject.unique())
        self.actions = sorted(self.man.action.unique())
        self.envs = sorted(self.man.env.unique())
        self.subject_idx = self.man.subject.map({s: i for i, s in enumerate(self.subjects)}).values
        self.action_idx = self.man.action.map({a: i for i, a in enumerate(self.actions)}).values
        self.env_idx = self.man.env.map({e: i for i, e in enumerate(self.envs)}).values

    def __len__(self):
        return len(self.man)

    def __getitem__(self, i):
        x, valid = self.points[i], self.valid[i]
        x = normalise(x, valid, self.norm, self.info["scales"])
        if self.augment:
            x = augment_clip(x, valid, self.rng)
            x = point_augment(x, valid, self.rng, self.point_aug, self.point_aug_p)
        elif self.tta != "none":
            x = point_augment(x, valid, np.random.default_rng([self.tta_seed, i]), self.tta, self.tta_p)
        return dict(points=torch.from_numpy(x), valid=torch.from_numpy(valid.copy()),
                    length=int(self.man.at[i, "length"]), id=int(self.subject_idx[i]),
                    action=int(self.action_idx[i]), env=int(self.env_idx[i]),
                    sample_id=self.man.at[i, "sample_id"])


class PKSampler(Sampler):
    """Batches of P subjects x K clips, each subject's K clips spanning >= 2
    activities when it has them, so triplet positives are cross-activity."""

    def __init__(self, subject_idx, action_idx, P=16, K=4, min_activities=2, seed=0):
        self.P, self.K, self.min_act = P, K, min_activities
        self.rng = np.random.default_rng(seed)
        self.by_subj = {}
        for i, (s, a) in enumerate(zip(subject_idx, action_idx)):
            self.by_subj.setdefault(int(s), {}).setdefault(int(a), []).append(i)
        self.eligible = [s for s, acts in self.by_subj.items()
                         if len(acts) >= min(min_activities, K) and sum(map(len, acts.values())) >= K]
        if len(self.eligible) < P:
            raise ValueError(f"only {len(self.eligible)} eligible subjects for P={P}")
        self.n_batches = max(1, len(subject_idx) // (P * K))

    def _pick(self, s):
        acts = list(self.by_subj[s])
        self.rng.shuffle(acts)
        out = []
        for j in range(self.K):  # round-robin over shuffled activities
            pool = self.by_subj[s][acts[j % len(acts)]]
            out.append(int(self.rng.choice(pool)))
        return out

    def __iter__(self):
        for _ in range(self.n_batches):
            subs = self.rng.choice(self.eligible, self.P, replace=False)
            yield [i for s in subs for i in self._pick(int(s))]

    def __len__(self):
        return self.n_batches
