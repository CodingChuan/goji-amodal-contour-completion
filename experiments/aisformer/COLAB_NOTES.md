# AISFormer Training Notes (Colab T4)

`run_aisformer_colab.ipynb` is the actual executed Google Colab notebook (`786 KB`, 26 cells; final training & inference run in **Cell 22**, with runtime patches applied in **Cells 18–21**).
Note that **Cell 24** retains the untouched initial template cell (`batch=8, max_iter=4525`); the actual executed run overrode it via `BATCH_SIZE=4` (`max_iter=9038`, exact 25 epochs).
During execution on an NVIDIA Tesla T4 GPU (Python 3.8.20, PyTorch 1.10.1+cu113, CUDA 11.3.1),
the following compatibility settings and fixes were applied to the upstream AISFormer repository:

- Installed `pycocotools` with `"cython<3"` via conda-forge and compiled `detectron2._C` with `gcc-10`/`g++-10`.
- Pinned `omegaconf==2.3.0` and `pytorch_toolbelt==0.5.0` (restores `L.JointLoss` and `L.BalancedBCEWithLogitsLoss`).
- Disabled hardcoded import-time dataset registrations (`register_kins()`, `register_COCOA()`, `register_D2SA()`) in `builtin.py`.
- Called `from tools.add_config import add_config; add_config(cfg)` before merging `configs/COCOA_cls-AmodalSeg/aisformer_R_50_FPN_1x_amodal_cocoa_cls.yaml`.
- Supplied all three required mask annotations (`segmentation`, `i_segmentation`, `bg_object_segmentation`) and decoded RLE dicts via `mask_util.decode` into `BitMasks` in `detection_utils.py`.
- Trained with `BATCH_SIZE=4`, `max_iter=9038` (25 epochs on 1,446 training images, 156 validation images), `base_lr=0.001`, `seed=2026`.

## Replaying the blinded review (Python 3.10+)

Run the scripts from a private copy of this directory. Review files, answer keys,
orchard images and individual responses are not bundled. Use only anonymized
reviewer IDs. CSV columns are review, token, decision and reviewer_id.

1. Place key_A.json and key_B.json beside the scripts and Review_A.html
   in ../review/. Run `python score_blind_review.py A.csv B.csv`.
2. If adjudication is needed, the script creates ../review/Review_C.html and
   key_C.json. Run `python score_blind_review.py A.csv B.csv C.csv` after
   adjudication. Use a fresh output directory for each replay.
3. To reproduce the comparison, run `python report_blind_review.py` with
   these scripts in a directory equivalent to natural_blind_s1/internal
   under aisformer_baseline_v1. The report reads aisformer_images.csv
   from aisformer_baseline_v1 and the prior final.csv and
   accepted_per_image_lengths.csv from the sibling directory
   draft5_cv_upgrade_v1/natural_blind_v2/results/adjudication.
