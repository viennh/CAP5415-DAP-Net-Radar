"""Rebuild a group's summary.md / summary.json / per_split.csv from the
results.json of every split directory under it (e.g. after re-running one fold,
which overwrites the group summary with that fold only).

    PYTHONPATH=code python3 -m train.resummarise runs/b0_pointmlp/mmfi_unseen [more groups...]
"""

import argparse
import glob
import json
import os

from train.train_id import summarise


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("groups", nargs="+", help="group directories holding <split>/results.json")
    args = ap.parse_args(argv)
    for g in args.groups:
        files = sorted(glob.glob(os.path.join(g, "*", "results.json")))
        if not files:
            print(f"{g}: no */results.json, skipped")
            continue
        results = []
        for f in files:
            with open(f) as fh:
                results.append(json.load(fh))
        print(f"== {g} ({len(results)} splits: {', '.join(r['split'] for r in results)})")
        # every scope present (train_full adds method-specific ones, e.g. abnet_biometrics)
        base = ("all", "within_env", "activity_prior", "id_motion", "fused")
        extra = sorted({k for r in results for k, v in r.items()
                        if k not in base and isinstance(v, dict) and any("rank1" in m for m in v.values()
                                                                        if isinstance(m, dict))})
        summarise(results, g, scopes=base + tuple(extra))


if __name__ == "__main__":
    main()
