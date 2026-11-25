"""MM-Fi (NeurIPS 2023) mmWave source.

Layout: <root>/E0x/S../A../mmwave/frameNNN.bin   (raw, 297 frames, 10 Hz)
        <root>/filtered_mmwave/E0x/S../A../frameNNN.bin   (filtered, lossy)
        <root>/MMFi_action_segments.csv
Raw columns are [x=range, y=lateral, z=up, intensity, doppler]; we reorder to
canonical [lateral, range, up, doppler, intensity] (UniMM-HAR swaps D and I).
One sample = one annotated repetition segment (inclusive, 1-based frames).
"""

import os
import re

import numpy as np
import pandas as pd

from ..common import Sample, block_assign

TO_CANONICAL = [1, 0, 2, 4, 3]
DAILY = {"A02", "A03", "A04", "A05", "A13", "A14", "A17", "A18", "A19", "A20", "A21", "A22", "A23", "A27"}
ACTION_NAMES = {
    "A01": "stretching", "A02": "chest expansion (horizontal)", "A03": "chest expansion (vertical)",
    "A04": "twist (left)", "A05": "twist (right)", "A06": "mark time", "A07": "limb extension (left)",
    "A08": "limb extension (right)", "A09": "lunge (left-front)", "A10": "lunge (right-front)",
    "A11": "limb extension (both)", "A12": "squat", "A13": "raising hand (left)", "A14": "raising hand (right)",
    "A15": "lunge (left side)", "A16": "lunge (right side)", "A17": "waving hand (left)",
    "A18": "waving hand (right)", "A19": "picking up things", "A20": "throwing (left)",
    "A21": "throwing (right)", "A22": "kicking (left)", "A23": "kicking (right)",
    "A24": "body extension (left)", "A25": "body extension (right)", "A26": "jumping up", "A27": "bowing",
}
FRAME_RE = re.compile(r"frame(\d+)\.bin$")


def parse_segments(text):
    segs = []
    for chunk in str(text).split(";"):
        chunk = chunk.strip()
        if "-" in chunk:
            a, b = chunk.split("-", 1)
            segs.append((int(a), int(b)))
    return segs


def recording_dir(root, env, subj, act, source):
    if source == "raw":
        return os.path.join(root, env, subj, act, "mmwave")
    return os.path.join(root, "filtered_mmwave", env, subj, act)


def load_frames(path):
    """frame number -> [N, 5] canonical array (missing files are absent keys)."""
    frames = {}
    for fn in os.listdir(path):
        m = FRAME_RE.search(fn)
        if m:
            a = np.fromfile(os.path.join(path, fn), dtype=np.float64)
            frames[int(m.group(1))] = a.reshape(-1, 5)[:, TO_CANONICAL] if a.size else np.zeros((0, 5))
    return frames


def iter_recordings(root, source="raw", subjects=None, guard=1, log=print):
    seg = pd.read_csv(os.path.join(root, "MMFi_action_segments.csv"))
    missing = {}
    for r in seg.itertuples():
        env, subj, act = r.Environment.strip(), r.Student.strip(), r.Action.strip()
        if subjects and subj not in subjects:
            continue
        path = recording_dir(root, env, subj, act, source)
        if not os.path.isdir(path):
            missing[subj] = missing.get(subj, 0) + 1
            continue
        frames = load_frames(path)
        segs = parse_segments(r.Segments)
        valid_segs = [(a, b) for a, b in segs if a <= b]
        blocks = block_assign(len(valid_segs), 2, guard)
        rec_id = f"mmfi_{env}_{subj}_{act}"
        out, k = [], 0
        for i, (a, b) in enumerate(segs):
            flag = "ok"
            if a > b:
                flag, blk = "inverted_segment", -1
            else:
                blk, k = int(blocks[k]), k + 1
            clip = [frames.get(t, np.zeros((0, 5))) for t in range(a, b + 1)] if a <= b else []
            missing_frames = sum(t not in frames for t in range(a, b + 1)) if a <= b else 0
            if flag == "ok" and missing_frames == len(clip):
                flag = "no_frames"
            elif flag == "ok" and missing_frames:
                flag = "partial_frames"  # e.g. an incompletely extracted recording
            out.append(Sample(clip, dict(
                sample_id=f"{rec_id}_r{i:02d}", dataset="mmfi", subject=f"mmfi_{subj}", env=env,
                session=f"mmfi_{env}", recording_id=rec_id, protocol=act, action=act,
                action_name=ACTION_NAMES.get(act, act), action_type="daily" if act in DAILY else "rehab",
                rep_idx=i, n_reps=len(segs), start_frame=a, end_frame=b, n_frames=max(b - a + 1, 0),
                missing_frames=missing_frames, block=blk, source=source, flag=flag)))
        yield out
    if missing:
        full = sorted(s for s, n in missing.items() if n >= 27)
        part = {s: 27 - n for s, n in sorted(missing.items()) if n < 27}
        log(f"[mmfi] {source} data: {len(full)} subject(s) absent ({full[0]}..{full[-1]}); "
            f"partially present (activities found): {part}" if full else
            f"[mmfi] {source} data partially present (activities found): {part}")
