"""DAP-BioNet benchmark: leakage-safe radar activity-biometrics data and protocols.

Pipeline (see README.md):
    sources/*  raw recordings -> canonical frames + sample metadata
    build      body isolation, [T, P, 5] tensors, manifest.csv, build_info.json
    splits     recording-level protocol splits (closed-set, cross-activity,
               held-out activity, unseen identity, cross-day pilot)
    evaluate   Rank-k / mAP / EER / TAR@FAR under gallery rules
    dataset    torch Dataset (normalisation modes) + cross-activity P x K sampler

Canonical point channels: [lateral, range, up, doppler (m/s), intensity].
"""

CHANNELS = ("lateral", "range", "up", "doppler", "intensity")
