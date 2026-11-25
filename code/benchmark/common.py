"""Shared preprocessing: body isolation, point sampling, temporal tensorisation."""

import hashlib
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Sample:
    """One benchmark sample before tensorisation.

    frames: list of [Ni, 5] float arrays in canonical channel order.
    meta:   manifest columns (sample_id, dataset, subject, env, session,
            recording_id, action, ...).
    """
    frames: list
    meta: dict = field(default_factory=dict)


def stable_seed(text):
    """Deterministic 32-bit seed from a string (independent of PYTHONHASHSEED)."""
    return int.from_bytes(hashlib.sha1(text.encode()).digest()[:4], "little")


def isolate_body(frames, radius=1.0, z_band=1.5):
    """Keep points near the person: horizontal distance to the clip's median
    position <= radius (m) and |z - median z| <= z_band (m).

    Removes multipath ghosts (e.g. MM-Fi points ~4 m below the sensor) and
    distant clutter. Returns (frames, kept_fraction).
    """
    nonempty = [f for f in frames if len(f)]
    if not nonempty:
        return frames, 1.0
    allp = np.concatenate(nonempty)
    c_lat, c_rng, c_z = np.median(allp[:, 0]), np.median(allp[:, 1]), np.median(allp[:, 2])
    out, kept = [], 0
    for f in frames:
        if len(f):
            m = (np.hypot(f[:, 0] - c_lat, f[:, 1] - c_rng) <= radius) & (np.abs(f[:, 2] - c_z) <= z_band)
            f = f[m]
            kept += len(f)
        out.append(f)
    return out, kept / len(allp)


def fps(xyz, m, rng):
    """Farthest point sampling on xyz; returns m indices."""
    n = len(xyz)
    idx = np.zeros(m, dtype=np.int64)
    dist = np.full(n, np.inf)
    far = int(rng.integers(n))
    for i in range(m):
        idx[i] = far
        dist = np.minimum(dist, ((xyz - xyz[far]) ** 2).sum(1))
        far = int(dist.argmax())
    return idx


def sample_points(pts, p, rng):
    """[N, 5] -> [p, 5]: FPS if N > p, resample with replacement if N < p.
    Returns (points, valid) where valid is False for an empty frame."""
    n = len(pts)
    if n == 0:
        return np.zeros((p, pts.shape[1] if pts.ndim == 2 else 5), np.float32), False
    if n > p:
        pts = pts[fps(pts[:, :3], p, rng)]
    elif n < p:
        pts = np.concatenate([pts, pts[rng.choice(n, p - n)]])
    return pts.astype(np.float32), True


def frame_indices(n, t, mode):
    """Frame indices for a clip of n frames -> t slots.

    pad:      n >= t -> uniform downsample (first and last kept, as DAP-Net
              makenpz); n < t -> 0..n-1 then trailing empty slots (-1).
    resample: always t indices by nearest-frame uniform resampling, so clip
              duration is not encoded by padding (tempo control).
    """
    if n == 0:
        return np.full(t, -1)
    if mode == "pad":
        if n < t:
            return np.concatenate([np.arange(n), np.full(t - n, -1)])
        idx = np.floor(np.arange(t) * (n - 1) / (t - 1) + 1e-8).astype(int)
        idx[0], idx[-1] = 0, n - 1
        return idx
    if mode == "resample":
        return np.clip(np.round(np.linspace(0, n - 1, t)).astype(int), 0, n - 1)
    raise ValueError(mode)


def tensorise(frames, t, p, mode, seed):
    """frames -> (points [t, p, 5] float32, valid [t] bool, npts [t] int)."""
    rng = np.random.default_rng(seed)
    x = np.zeros((t, p, 5), np.float32)
    valid = np.zeros(t, bool)
    npts = np.zeros(t, np.int32)
    for k, i in enumerate(frame_indices(len(frames), t, mode)):
        if i < 0:
            continue
        x[k], valid[k] = sample_points(np.asarray(frames[i], np.float64), p, rng)
        npts[k] = len(frames[i])
    return x, valid, npts


def block_assign(n, n_blocks=2, guard=1):
    """Assign items 0..n-1 (in temporal order) to contiguous blocks; items
    within `guard` of a block boundary get -1 so blocks never touch."""
    if n == 0:
        return np.zeros(0, int)
    edges = np.linspace(0, n, n_blocks + 1).round().astype(int)
    blk = np.searchsorted(edges[1:], np.arange(n), side="right")
    for e in edges[1:-1]:
        blk[max(0, e - guard):min(n, e + guard)] = -1
    return blk
