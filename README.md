# Tacholess Angle-Domain Soft Measurement of Tool Wear for Unseen Tools With Scarce Labels

Code, extracted features, all predictions and the record of the frozen design for the paper of the same title (submitted to *IEEE Transactions on Instrumentation and Measurement*).
License: MIT (code). The PHM 2010, NASA milling and University of Ottawa bearing data are not redistributed; obtain them from their providers.

All paths are relative to this folder; no absolute paths are used.

## Layout
- `code/` – PHM 2010 pipeline
  - `prep.py` → `<tool>_compact.npz` (run with the raw PHM 2010 CSVs under `data/phm2010/<tool>/`)
  - `feat.py`, `feat2.py` → `<tool>_feat.npz`, `<tool>_feat2.npz` (angle-/time-view features, cut statistics, 238 multi-domain features)
  - `exp_main.py`, `exp_v2.py`, `ensemble.py`, `final_v3.py`, `frac_members.py`, `usage_baseline.py`, `ours_usage.py`, `phm_hybrid.py`, `anal.py`, `archard.py` – all methods under the strict and reduced-data protocols
  - `feat_vs.py`, `vs_eval.py`, `vs_summary.py` – semi-synthetic speed variation (time-warped PHM 2010 signals)
  - `sim.py`, `tacholess_sim.py` – spinning-process simulator and tacholess angle check
  - `ag.py`, `crcb.py`, `crcb500.py` – NumPy reimplementation of CNN-ResNet-CBAM-BiGRU; `crcb_torch.py` – PyTorch cross-check (Section S9)
  - `tables2.py`, `tables3.py`, `fig_*.py`, `figstyle.py`, `figdata.py` – tables and figures
- `external/` – NASA milling (`nasa_mill.py`, `nasa_post.py`, `nasa_extrap.py`, `nasa_hybrid.py`) and Ottawa bearing (`ottawa_tacho.py`, `ottawa_cond.py`, `ott_classify.py`) scripts, results, and `design_frozen.txt` (record of the frozen design with SHA-256 hashes)
- `features/` – extracted features of C1–C6, `figdata.npz`, `vs/` (time-warped features)
- `results/` – all predictions and metrics (JSON)
- `data/` – place raw data here: `data/phm2010/c1 …`, `data/mill.mat` (NASA), Ottawa records as described in `external/ottawa_tacho.py` (not redistributed; see the data references in the paper)

## Running
Scripts that read features expect the `*_feat*.npz` files in the working directory (copy them from `features/`) and write results to `../results/`.
`nasa_mill.py` reads `data/mill.mat`, or the path in the environment variable `NASA_MILL_MAT`.

Tested with Python 3.11, NumPy 2.x, SciPy 1.17, scikit-learn 1.9, PyTorch 2.x (only for `crcb_torch.py`).

## Note on hashes
`design_frozen.txt` lists the SHA-256 hashes of the evaluation scripts at the time each design decision was recorded.
- `code/exp_v2.py` and `external/nasa_hybrid.py` are released byte-identical to their recorded versions (hashes `ee29b786…` and `dbbd2d67…`); `exp_v2.py` therefore still writes to `res/` in the working directory.
- `external/nasa_mill.py` is the final evaluation script. Its data path (`MAT = ...`) was changed from a machine-specific absolute path to a relative path for release, so its hash differs from the recorded ones.
