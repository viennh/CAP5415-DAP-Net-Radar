"""Build benchmark tensors and manifest from raw recordings.

    PYTHONPATH=code python3 -m benchmark.build --dataset mmfi \
        --root Data/Datasets/MMFi_dataset/data --out Data/processed/dap_bionet
    PYTHONPATH=code python3 -m benchmark.build --dataset mmadl \
        --root Data/Datasets/mm-ADL/data/mm-ADL-v1.0 --out Data/processed/dap_bionet

Writes <out>/<dataset>/:
    T{T}P{P}.npz   points_{mode} [N,T,P,5] float32, valid_{mode} [N,T] bool,
                   npts_{mode} [N,T] int32 for mode in {pad, resample}
    manifest.csv   one row per sample; row i <-> array index i
    build_info.json  parameters, counts, flags, channel order, global scales
Points are stored in metric units, unnormalised (normalisation is a loader option).
"""

import argparse
import json
import os
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from . import CHANNELS
from .common import isolate_body, stable_seed, tensorise
from .sources import mmadl, mmfi

MODES = ("pad", "resample")


def process(args):
    smp, t, p, isolate, radius, z_band = args
    frames = smp.frames
    kept = 1.0
    if isolate:
        frames, kept = isolate_body(frames, radius, z_band)
    seed = stable_seed(smp.meta["sample_id"])
    out = {m: tensorise(frames, t, p, m, seed) for m in MODES}
    nonempty = [f for f in frames if len(f)]
    pts = np.concatenate(nonempty) if nonempty else np.zeros((0, 5))
    meta = dict(smp.meta, length=len(frames), kept_frac=round(kept, 4),
                pts_median=float(np.median([len(f) for f in frames])) if frames else 0.0)
    if meta["flag"] == "ok" and not len(pts):
        meta["flag"] = "empty_after_isolation"
    # small point subsample for global scale estimation
    sub = pts[:: max(1, len(pts) // 200)][:, 3:5] if len(pts) else np.zeros((0, 2))
    return meta, out, sub


def git_hash():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=["mmfi", "mmadl"], required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default="Data/processed/dap_bionet")
    ap.add_argument("--T", type=int, default=32)
    ap.add_argument("--P", type=int, default=64)
    ap.add_argument("--source", choices=["raw", "filtered"], default="raw", help="MM-Fi only")
    ap.add_argument("--subjects", nargs="*", help="restrict to these subject ids (e.g. S01 sub-02)")
    ap.add_argument("--no-isolate", action="store_true", help="disable body isolation")
    ap.add_argument("--radius", type=float, default=1.0, help="isolation: horizontal radius (m)")
    ap.add_argument("--z-band", type=float, default=1.5, help="isolation: vertical half-band (m)")
    ap.add_argument("--all-points", action="store_true", help="mm-ADL: keep untracked points too")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    args = ap.parse_args(argv)

    t0 = time.time()
    logs = []
    log = lambda s: (print(s), logs.append(s))
    if args.dataset == "mmfi":
        recs = mmfi.iter_recordings(args.root, source=args.source, subjects=args.subjects, log=log)
    else:
        recs = mmadl.iter_recordings(args.root, t=args.T, tracked_only=not args.all_points,
                                     subjects=args.subjects, log=log)

    metas, arrays = [], {m: ([], [], []) for m in MODES}
    subs = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for k, samples in enumerate(recs):
            jobs = [(s, args.T, args.P, not args.no_isolate, args.radius, args.z_band) for s in samples]
            for meta, out, sub in ex.map(process, jobs, chunksize=8):
                metas.append(meta)
                subs.append(sub)
                for m in MODES:
                    for lst, arr in zip(arrays[m], out[m]):
                        lst.append(arr)
            if (k + 1) % 50 == 0:
                print(f"  {k + 1} recordings, {len(metas)} samples, {time.time() - t0:.0f}s")
    if not metas:
        raise SystemExit("no samples built: check --root / --subjects")

    man = pd.DataFrame(metas)
    man.insert(0, "index", np.arange(len(man)))
    out_dir = os.path.join(args.out, args.dataset)
    os.makedirs(out_dir, exist_ok=True)
    npz = os.path.join(out_dir, f"T{args.T}P{args.P}.npz")
    np.savez(npz, **{f"{name}_{m}": np.stack(arrays[m][j])
                     for m in MODES for j, name in enumerate(("points", "valid", "npts"))})
    man.to_csv(os.path.join(out_dir, "manifest.csv"), index=False)

    allsub = np.concatenate(subs) if subs else np.zeros((0, 2))
    ok = man.flag == "ok"
    info = dict(
        dataset=args.dataset, root=os.path.abspath(args.root), T=args.T, P=args.P, modes=list(MODES),
        channels=list(CHANNELS), units="metres, m/s, sensor-native intensity (unnormalised)",
        isolation=None if args.no_isolate else dict(radius=args.radius, z_band=args.z_band),
        options=dict(source=args.source, subjects=args.subjects, tracked_only=not args.all_points),
        counts=dict(samples=len(man), ok=int(ok.sum()), subjects=int(man.subject.nunique()),
                    recordings=int(man.recording_id.nunique()), actions=int(man.action.nunique()),
                    envs=int(man.env.nunique()), sessions=int(man.session.nunique())),
        flags=man.flag.value_counts().to_dict(),
        scales=dict(doppler_abs_p999=float(np.quantile(np.abs(allsub[:, 0]), .999)) if len(allsub) else 1.0,
                    intensity_log1p_p99=float(np.quantile(np.log1p(np.clip(allsub[:, 1], 0, None)), .99))
                    if len(allsub) else 1.0),
        kept_frac_median=float(man.kept_frac.median()), git=git_hash(),
        built=time.strftime("%Y-%m-%dT%H:%M:%S%z"), seconds=round(time.time() - t0, 1), log=logs)
    with open(os.path.join(out_dir, "build_info.json"), "w") as f:
        json.dump(info, f, indent=2)
    print(json.dumps({k: info[k] for k in ("counts", "flags", "scales", "kept_frac_median", "seconds")}, indent=2))
    print("wrote", npz)


if __name__ == "__main__":
    main()
