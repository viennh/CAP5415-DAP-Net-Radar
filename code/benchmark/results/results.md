PYTHONPATH=code python3 -m benchmark.build  --dataset mmfi  --root Data/Datasets/MMFi_dataset/data
  50 recordings, 899 samples, 7s

  100 recordings, 1816 samples, 14s

  150 recordings, 2608 samples, 21s


  200 recordings, 3401 samples, 29s



  250 recordings, 4161 samples, 37s



  300 recordings, 4889 samples, 43s
  350 recordings, 5559 samples, 45s
  400 recordings, 6235 samples, 45s
  450 recordings, 7106 samples, 46s
  500 recordings, 7880 samples, 46s
  550 recordings, 8571 samples, 46s
  600 recordings, 9245 samples, 47s
  650 recordings, 10020 samples, 47s
  700 recordings, 10928 samples, 48s
  750 recordings, 11717 samples, 48s
  800 recordings, 12428 samples, 48s
  850 recordings, 13156 samples, 49s
  900 recordings, 13790 samples, 49s
  950 recordings, 14616 samples, 50s
  1000 recordings, 15331 samples, 50s
  1050 recordings, 16005 samples, 51s
{
  "counts": {
    "samples": 16448,
    "ok": 16432,
    "subjects": 40,
    "recordings": 1080,
    "actions": 27,
    "envs": 4,
    "sessions": 4
  },
  "flags": {
    "ok": 16432,
    "empty_after_isolation": 15,
    "inverted_segment": 1
  },
  "scales": {
    "doppler_abs_p999": 3.626094102859497,
    "intensity_log1p_p99": 3.3603753606509468
  },
  "kept_frac_median": 0.86455,
  "seconds": 51.9
}
wrote Data/processed/dap_bionet/mmfi/T32P64.npz


 PYTHONPATH=code python3 -m benchmark.build  --dataset mmadl --root Data/Datasets/mm-ADL/data/mm-ADL-v1.0





  50 recordings, 13965 samples, 43s
[mmadl] dropped episodes by label: {'DELETE': 41, 'Kneeling-Stationary': 6, 'Transition-Kneeling-to-Stand': 6}
{
  "counts": {
    "samples": 15465,
    "ok": 15465,
    "subjects": 11,
    "recordings": 55,
    "actions": 10,
    "envs": 3,
    "sessions": 6
  },
  "flags": {
    "ok": 15465
  },
  "scales": {
    "doppler_abs_p999": 2.01796,
    "intensity_log1p_p99": 5.37989735354046
  },
  "kept_frac_median": 0.9988,
  "seconds": 49.1
}
wrote Data/processed/dap_bionet/mmadl/T32P64.npz



PYTHONPATH=code python3 -m benchmark.splits --dataset mmfi
mmfi: 16432 / 16448 samples usable
           name  train  train_ids  val  val_ids  gallery  gallery_ids  probe  probe_ids
    mmfi_closed   7120         40    0        0     7120           40   7152         40
 mmfi_unseen_f0  11373         28 1712        4     3347            8   3347          8
mmfi_heldout_f0   8694         28 1332        4     2509            8    838          8
 mmfi_unseen_f1  11543         28 1658        4     3231            8   3231          8
mmfi_heldout_f1   8795         28 1267        4     2473            8    758          8
 mmfi_unseen_f2  11487         28 1705        4     3240            8   3240          8
mmfi_heldout_f2   8782         28 1279        4     2474            8    766          8
 mmfi_unseen_f3  11481         28 1593        4     3358            8   3358          8
mmfi_heldout_f3   8735         28 1220        4     2580            8    778          8
 mmfi_unseen_f4  11390         28 1786        4     3256            8   3256          8
mmfi_heldout_f4   8696         28 1340        4     2499            8    757          8
all 11 splits passed leakage checks -> Data/processed/dap_bionet/splits


 PYTHONPATH=code python3 -m benchmark.splits --dataset mmadl
mmadl: 15465 / 15465 samples usable
            name  train  train_ids  val  val_ids  gallery  gallery_ids  probe  probe_ids
    mmadl_closed   7513         11    0        0     7513           11   7500         11
 mmadl_unseen_f0   8250          6 2583        2     4632            3   4632          3
mmadl_heldout_f0   7500          6 2349        2     4185            3    447          3
 mmadl_unseen_f1  10040          7 2583        2     2842            2   2842          2
mmadl_heldout_f1   9079          7 2349        2     2606            2    236          2
 mmadl_unseen_f2   9707          7 2890        2     2868            2   2868          2
mmadl_heldout_f2   8811          7 2606        2     2617            2    251          2
 mmadl_unseen_f3  10086          7 3042        2     2337            2   2337          2
mmadl_heldout_f3   9141          7 2785        2     2108            2    229          2
 mmadl_unseen_f4   9883          7 2796        2     2786            2   2786          2
mmadl_heldout_f4   8972          7 2544        2     2518            2    268          2
  mmadl_crossday  12741         11    0        0     1721            3   2724          3
all 12 splits passed leakage checks -> Data/processed/dap_bionet/splits