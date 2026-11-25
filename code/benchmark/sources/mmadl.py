"""mm-ADL (Zenodo 10.5281/zenodo.22405011) source.

Layout: <root>/recordings/sub-XX/protocol-<p>/run-YY/{radar_data,frame_labels,timestamps}.csv
radar_data: Frame Number, X (lateral), Y (range), Z (up), velocity, snr, timestamp, target_id
            (sub-07..11 add elevation, azimuth, rangeVal; a few rows are truncated)
frame_labels: change-point labels in CAMERA frames ('END' closes the run);
timestamps: camera frame -> Unix time, the bridge to radar frames.
One sample = a T-frame radar window: centred on a short episode, or tiled
(non-overlapping) inside a long one.
"""

import os
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from ..common import Sample, block_assign

RADAR_COLS = ["Frame Number", "X", "Y", "Z", "velocity", "snr", "timestamp", "target_id"]
LABEL_FIX = {"LayFloor": "LayFloor-Stationary", "Transition-Sit-to-Laybed": "Transition-Sit-to-LayBed"}
DROP_LABELS = {"DELETE", "END", "Kneeling-Stationary", "Transition-Kneeling-to-Stand"}


def load_taxonomy(root):
    tax = pd.read_csv(os.path.join(root, "metadata", "label_taxonomy.csv"), encoding="utf-8-sig")
    return {r.raw_label: (int(r.class_id), r.display_name) for r in tax.itertuples()}


def drop_duplicate_logs(d, max_gap=0.2):
    """Drop (frame, timestamp) parts that repeat an earlier part of the same frame
    number within max_gap seconds (a frame written twice)."""
    parts = d[["Frame Number", "timestamp"]].drop_duplicates().sort_values(["Frame Number", "timestamp"])
    dt = parts.groupby("Frame Number").timestamp.diff()
    drop = parts[dt < max_gap]
    if drop.empty:
        return d
    key = pd.MultiIndex.from_frame(d[["Frame Number", "timestamp"]])
    return d[~key.isin(pd.MultiIndex.from_frame(drop))]


def load_radar(run_dir, tracked_only=True):
    d = pd.read_csv(os.path.join(run_dir, "radar_data.csv"), usecols=RADAR_COLS,
                    on_bad_lines="skip", low_memory=False).apply(pd.to_numeric, errors="coerce").dropna()
    # truncated writes can leave shifted rows (e.g. timestamp 26.5, target_id 1.7e9)
    d = d[d.target_id.between(-1, 255) & ((d.timestamp - d.timestamp.median()).abs() < 86400)]
    if tracked_only:  # 0-252 tracked target; 253-255 noise/untracked
        d = d[d.target_id.between(0, 252)]
    # Frame numbers repeat in two ways: (a) a frame logged twice ~one frame period later
    # (89 cases, identical points) -> drop the repeat; (b) sub-07/fall/run-02 splices two
    # recordings ~25 min apart -> different frames, kept apart by timestamp. Frames are then
    # time-sorted, which searchsorted (label projection) requires.
    d = drop_duplicate_logs(d)
    frames, ts = [], []
    for (t, _), g in d.groupby(["timestamp", "Frame Number"], sort=True):
        frames.append(g[["X", "Y", "Z", "velocity", "snr"]].to_numpy(np.float64))
        ts.append(float(t))
    ts = np.asarray(ts)
    if len(ts) > 1 and not (np.diff(ts) > 0).all():
        raise ValueError(f"{run_dir}: radar timestamps not strictly increasing after sorting")
    return frames, ts


def load_episodes(run_dir):
    """-> list of (raw_label, t_start, t_end) in Unix seconds."""
    cam = pd.read_csv(os.path.join(run_dir, "timestamps.csv")).set_index("Frame")["Timestamp"]
    rows = pd.read_csv(os.path.join(run_dir, "frame_labels.csv")).to_dict("records")
    eps = []
    for cur, nxt in zip(rows, rows[1:]):
        lab = str(cur["Label"]).strip()
        if lab.upper() == "END":
            break
        if cur["Frame"] in cam.index and nxt["Frame"] in cam.index:
            eps.append((LABEL_FIX.get(lab, lab), float(cam[cur["Frame"]]), float(cam[nxt["Frame"]])))
    return eps


def windows_for(a, b, n_total, t):
    """Radar-frame windows for an episode spanning frames [a, b)."""
    n = b - a
    if n <= 0:
        return []
    if n <= t:
        s = int(np.clip((a + b) // 2 - t // 2, 0, max(n_total - t, 0)))
        return [(s, min(s + t, n_total))]
    k = n // t
    off = a + (n - k * t) // 2
    return [(off + i * t, off + (i + 1) * t) for i in range(k)]


def iter_recordings(root, t=32, tracked_only=True, subjects=None, guard=1, log=print):
    tax = load_taxonomy(root)
    man = pd.read_csv(os.path.join(root, "metadata", "recording_manifest.csv"))
    dropped = {}
    for r in man.itertuples():
        if subjects and r.subject_id not in subjects:
            continue
        run_dir = os.path.join(root, r.release_path)
        frames, ts = load_radar(run_dir, tracked_only)
        if not frames:
            log(f"[mmadl] no radar frames in {r.recording_id}")
            continue
        date = datetime.fromtimestamp(ts[0], tz=timezone.utc)
        rec_id = f"mmadl_{r.subject_id}_{r.collection_protocol}_{r.run_id}"
        dt = float(np.median(np.diff(ts))) if len(ts) > 1 else 0.05
        out = []
        for e, (lab, t0, t1) in enumerate(load_episodes(run_dir)):
            if lab in DROP_LABELS or lab not in tax:
                dropped[lab] = dropped.get(lab, 0) + 1
                continue
            cid, name = tax[lab]
            a, b = (int(v) for v in np.searchsorted(ts, [t0, t1]))
            wins = windows_for(a, b, len(frames), t)
            for w, (s, f) in enumerate(wins):
                span = ts[f - 1] - ts[s]
                out.append(Sample(frames[s:f], dict(
                    sample_id=f"{rec_id}_e{e:03d}_w{w:02d}", dataset="mmadl", subject=f"mmadl_{r.subject_id}",
                    env=f"mmadl_{date:%Y-%m}", session=f"mmadl_{date:%Y-%m-%d}", recording_id=rec_id,
                    protocol=r.collection_protocol, action=name, action_name=name, action_raw=lab, class_id=cid,
                    rep_idx=e, n_reps=-1, window_idx=w, n_windows=len(wins), start_frame=s, end_frame=f - 1,
                    n_frames=b - a, coverage=round(min(b - a, f - s) / t, 3), duration_s=round(t1 - t0, 3),
                    gap=bool(span > 1.5 * dt * (f - s - 1)), block=-1, source="raw", flag="ok")))
        # closed-set blocks: per (recording, action), in temporal order
        by_action = {}
        for smp in out:
            by_action.setdefault(smp.meta["action"], []).append(smp)
        for group in by_action.values():
            for smp, blk in zip(group, block_assign(len(group), 2, guard)):
                smp.meta["block"] = int(blk)
        yield out
    if dropped:
        log(f"[mmadl] dropped episodes by label: {dropped}")
