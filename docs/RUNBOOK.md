# Run book: from raw data to charts

One path, in order. Every command is copy-paste. Where a step runs is marked **[local]** (your Linux machine) or **[Kaggle]**.

```
 Zenodo zip ─► manifest ─► folds ─► cache ─► Kaggle dataset ─► Kaggle notebook (train) ─► pull results ─► analysis notebook ─► tag + log
  [local]      [local]     [local]  [local]    [local→Kaggle]      [Kaggle GPU]            [local]          [local]            [local]
```

Contents: 1 Versions · 2 One-time setup · 3 Data → cache · 4 Kaggle dataset · 5 Kaggle notebook · 6 Experiments · 7 Pull results · 8 Analysis notebook · 9 Record the run · 10 Reproduce an old run · 11 Troubleshooting · 12 Checklist

---

## 1. Environment and versions

Library versions change results slightly and can break code, so they are recorded and pinned where possible.

### 1.1 Local tools (tested)
Everything in `requirements-local.txt` was exercised by the scripts in this repo.

| Tool | Version | Used for |
|---|---|---|
| uv | 0.11.32 | runs every local command in a throwaway environment |
| Python | 3.13 | |
| numpy / pandas / scikit-learn | 2.5.5 / 3.1.2 / 1.9.1 | manifest, folds, cache, analysis |
| rasterio | 1.5.2 | reading the GeoTIFFs |
| matplotlib | 3.11.2 | charts |
| kaggle (CLI) | 2.2.5 | pulling results |
| jupyter, ipykernel, nbformat | latest / 7.4.0 / 5.11.1 | the analysis notebook |

Use it as `uv run --with-requirements requirements-local.txt <command>`.

### 1.2 Training environment (Kaggle)
Training code was only smoke-tested on CPU here, with these versions: **torch 2.15.0, segmentation-models-pytorch 0.6.0, transformers 5.25.1, timm 1.0.31, huggingface-hub 2.5.0** (Python 3.13).

**The Kaggle versions behind the baseline, Version A and Version B were not recorded and cannot be recovered.** Kaggle supplies torch and transformers; the notebook installs `segmentation-models-pytorch` unpinned (whatever was newest that day).

From now on they are recorded in two places, with no action from you:
1. The first cells of the notebook print Python, GPU, driver and library versions (`!python --version`, `nvidia-smi`, `pip list`).
2. Every run's `done.json` contains `env` (Python, torch, CUDA, GPU name, segmentation_models_pytorch, transformers, timm, numpy, pandas) and `env.nga_train_blob_sha1` (a fingerprint of the exact `nga_train.py`).

After the first run with the new script, read them back and copy them into this table:
```bash
python3 -c "import json,glob;f=sorted(glob.glob('results/pulled/*/*/done.json'))[-1];print(f);print(json.load(open(f)).get('env'))"
```
| Item | Value (fill in after the next run) |
|---|---|
| Python / CUDA / GPU | |
| torch | |
| segmentation_models_pytorch | |
| transformers / timm | |

When you have those numbers, pin them: change the first notebook line to `!pip install -q "segmentation-models-pytorch==<version>"`. Kaggle's own preinstalled packages change when Kaggle updates its image, so keep the printed list with each result.

### 1.3 Pretrained weights
Downloaded at run time (Internet must be on): ResNet-34 ImageNet weights for U-Net and DeepLabV3+, and `nvidia/mit-b1` from Hugging Face for SegFormer. The "unauthenticated requests" warning and the "MISSING decode_head…" load report are expected.

---

## 2. One-time setup  [local]

1. Install uv: https://docs.astral.sh/uv/
2. Clone the repo: `git clone https://github.com/JJenus/nga-oil-spill-segmentation && cd nga-oil-spill-segmentation`
3. Kaggle API token (for pulling results): Kaggle → Settings → API → create a token, then save it as `~/.kaggle/kaggle.json` (`chmod 600`) or set `KAGGLE_API_TOKEN`, following what the Kaggle page shows. Never paste it into chat or commit it.
4. Test it: `uv run --with-requirements requirements-local.txt kaggle kernels list --mine`

---

## 3. Data → cache  [local, once]

### 3.1 Get NGA-Spill
Download the zip from the Zenodo record: DOI 10.5281/zenodo.20111599 (licence CC BY 4.0: credit the record when you publish). Unzip it so that every date folder holds `images/*.tif` and `masks/*.tif`:
```
NGA-Spill/<date>/images/<tile>_<date>.tif
NGA-Spill/<date>/masks/<tile>_<date>.tif
```
Expect 1058 pairs, about 4.5 GB.

### 3.2 Manifest (inspects every file, writes `manifest.csv`)
```bash
uv run --with-requirements requirements-local.txt python make_manifest.py NGA-Spill
```
Check the printed summary: `files 1058 | crs {'EPSG:32632'} | bands {2}`, mask values `[0, 1]`.

### 3.3 Folds (leak-free splits, seconds)
```bash
uv run --with-requirements requirements-local.txt python make_folds.py manifest.csv
```
Writes `nga_folds.csv`. Expect 486 tiles, 1058 pairs, five folds of about 211 pairs, and the line `checked: min km between any test and train tile >= buffer for every fold`. This file is small and **is committed to git** (the charts need it); it is seeded, so rerunning with the pinned versions should give the same file (a different scikit-learn can change the clustering, so compare before replacing it).

### 3.4 Cache (compact copy of the data, minutes)
```bash
uv run --with-requirements requirements-local.txt python prep_cache.py --root . --folds nga_folds.csv --out cache --quicklook
```
Expect: 1 tile dropped (`2983_2016_11_18`, under 50% valid pixels), 4 tiles with some invalid pixels, `cache/` about 1.4 GB. Files: `nga_images.npy`, `nga_masks.npy`, `nga_meta.csv`, `nga_stats.json`, `ql_*.png`.

**Open the three `ql_*.png` sheets before training** (outlines should follow dark features; see the README label review for what to expect).

---

## 4. Kaggle dataset  [local → Kaggle, once per data change]

The notebook finds the data by searching for `nga_meta.csv`, so the dataset name does not matter, but the notebook assumes it is private and called `nga-cache`.

**Web:** Kaggle → Datasets → New Dataset → drag the files of `cache/` (not the folder itself) → title `nga-cache` → Private → Create.

**CLI (same result):**
```bash
cp nga_train.py cache/            # only needed for the "script inside the dataset" mode (see 5.3)
uv run --with-requirements requirements-local.txt kaggle datasets init -p cache      # then edit dataset-metadata.json: id "JJenus/nga-cache", title "nga-cache"
uv run --with-requirements requirements-local.txt kaggle datasets create -p cache -r zip
# later changes:  kaggle datasets version -p cache -m "what changed" -r zip
```
Do not commit `cache/` or `dataset-metadata.json` with your Kaggle username changed unless you mean to.

---

## 5. Kaggle notebook  [Kaggle]

### 5.1 Create it once
1. Kaggle → Code → New Notebook → File → **Import Notebook** → upload `kaggle_runbook.ipynb`.
2. Title it **`nga-oil-spill-segmentation-experiments`** (its URL slug is what `pull_results.py` uses).
3. Right panel → **Session options / Notebook options**:
   - Accelerator: **GPU** (T4 or P100; the script uses one GPU)
   - Internet: **On** (pretrained weights)
   - Persistence: not needed
4. Right panel → **Add Input** → your `nga-cache` dataset.

### 5.2 Interactive test first (minutes)
Edit the `RUN` list in the "Ablations and hold-outs" cell to a tiny job, or run the smoke test from the README (`--epochs 3`, one model). Press Run All and watch for: GPU line printed, versions printed, `fold0_unet_vv3: train 456 val 212 test 210 device cuda`, then per-epoch lines. If this works, the long run will. Epoch time should be about 12–16 s once data is read (the first epoch of a session is slower).

### 5.3 Which code runs
Two modes, set by `CODE_TAG` in the first code cell:
- `CODE_TAG = None` (default): uses `nga_train.py` **inside the dataset**. Copy the current file into the dataset and bump the dataset version whenever the code changes. Easy to forget.
- `CODE_TAG = 'kaggle-v5-whatever'`: clones that git tag from GitHub (repo is public) and runs exactly that code. Needs Internet on and the tag pushed. **Recommended**, because the tag then identifies the code of the run.

### 5.4 The real run (a "version")
1. Set `RUN` in the experiments cell (section 6).
2. Top right **Save Version** → **Save & Run All (Commit)** → Create. It runs in the background; you can close the tab.
3. The Versions panel shows the number (v1, v2, …), status and log. Write down which version is which experiment (section 9).
4. Queue times vary (an hour or more at busy times). Check your remaining weekly GPU quota on Kaggle's profile or Settings page; limits change, so read the current figure there.
5. A new version starts with an **empty** `/kaggle/working`; finished runs are skipped only inside one session. So do not split one experiment over two versions.

---

## 6. Experiments

Edit `RUN` and the notebook runs the matching commands (`SCRIPT` is the training file, `DATA` the data folder, `OUT` the output folder):

| `RUN` item | What it tests | Runs | Command |
|---|---|---|---|
| (baseline, commented out) | 3 models × 5 folds | 15 | `python {SCRIPT} all --data {DATA} --out {OUT} --exps fold0,fold1,fold2,fold3,fold4` |
| `holdouts` | new region (`bay`) and new dates (`time`), 3 models | 6 | `… all --exps bay,time` |
| `cap50` | drop training tiles above 50% oil | 5 | `… all --exps {ALL} --models segformer --max_train_oil 0.5 --tag _cap50` |
| `vvvh` | VV, VH, VV−VH input | 5 | `… all --exps {ALL} --models segformer --input vvvh` |
| `scratch` | no ImageNet weights | 5 | `… all --exps {ALL} --models segformer --pretrained 0 --tag _scratch` |

Timing seen: Version A (6 runs) about 36 minutes of training. Run A and B as separate versions to stay inside session limits.

**Sanity check that the pipeline reproduces** (5-fold mean, test folds; expect agreement within about 0.02, because GPUs are not fully deterministic even with the same seed):
SegFormer pooled IoU 0.852, DeepLabV3+ 0.834, U-Net 0.823, weighted fusion 0.848 (per-tile 0.752, ≤30% 0.827). Bayelsa hold-out 0.850, Dec-2016 hold-out 0.859.

Other switches in `nga_train.py` (defaults in brackets): `--epochs` [25], `--patience` [8], `--bs` [8], `--crop` [384], `--seed` [0], `--input` [vv3], `--models`, `--exps`, `--tag`, `--pretrained` [1], `--max_train_oil` [1.0], `--tta` [1]. Use `--tag` for any new variant so outputs do not overwrite each other.

New experiments: run something **new** with a new `--tag`; never reuse a tag for different settings.

---

## 7. Pull results  [local]

After the version finishes (status **Complete**):
```bash
# small result files only (done.json, log.csv, fuse_*.json): seconds
uv run --with-requirements requirements-local.txt python pull_results.py JJenus/nga-oil-spill-segmentation-experiments --version <N>

# also the saved predictions, for the prediction charts (30–60 MB per model)
uv run --with-requirements requirements-local.txt python pull_results.py JJenus/nga-oil-spill-segmentation-experiments --version <N> --predictions
```
- Without `--version` you get the latest. Use `--version` so a later run cannot change what you pulled.
- Small files go to `results/pulled/<kernel>_v<N>/` (commit these). Predictions go to `results/pulled_heavy/` (git-ignored).
- It then rebuilds `results/runs.csv, epochs.csv, fused.csv, fusion_settings.csv` from `results/raw_logs/*.txt` plus everything in `results/pulled/`.
- Download by hand instead: `pull_results.py --from-dir <folder> --label <name>`.
- Older versions of the notebook may not have saved predictions; check with the Kaggle Output tab.

---

## 8. Analysis notebook  [local]

```bash
uv run --with-requirements requirements-local.txt jupyter lab      # open analysis_notebook.ipynb
```
Run the whole notebook (**Run All**), not single cells: later cells depend on earlier ones. It:
1. finds the repo, `nga_folds.csv`, and the saved results;
2. rebuilds the tables;
3. draws charts 01–09 (nothing is stored in the repo; the notebook draws them every time) and shows them below the cell;
4. draws the prediction charts P1–P4 if predictions were pulled **and** the cache is found. If it prints `skipped. cache found: None`, set `CACHE_DIR = Path('/path/to/cache')` at the top of that cell and run it again;
5. runs the label audit (`results/label_audit_candidates.csv`) and the re-scoring (`results/rescore_<exp>.csv`).

To keep the charts: **File → Save and Export Notebook As → HTML** (images are embedded), or right-click a chart → Save Image. How to read each chart: `docs/RESEARCH_LOG.md` §13.

---

## 9. Record the run  [local]

Every Kaggle version should be traceable. Do this once per version:
```bash
git add results/pulled results/*.csv
git commit -m "Results: Kaggle v<N> (<what it tested>)"
git tag -a kaggle-v<N>-<what> -m "Kaggle v<N>: <what>, code as run"      # tag the code that ran (see 5.3)
git push origin main --tags
```
Then add a row to the experiment register in `docs/RESEARCH_LOG.md` §12 (date, what, version number, tag) and copy the environment values into section 1.2 of this file the first time.

**Tag before you run**, not after, if you use `CODE_TAG`: `git tag -a kaggle-v5-… -m "…" && git push origin kaggle-v5-…`.

Tags so far: `kaggle-baseline` → 9929bd3, `kaggle-A-holdouts` and `kaggle-B-ablations` → 0b1e519 (see README for how they were derived).

---

## 10. Reproduce an old run

1. Find the code: `git checkout <tag>` (or, from a `done.json` with `env.nga_train_blob_sha1`: `git log --all --find-object=<hash> -- nga_train.py`).
2. Use the same data: the cache is deterministic from `nga_folds.csv` and the NGA-Spill zip (`prep_cache.py` uses fixed seeds); keep the same dataset version on Kaggle.
3. Run the same command from the table in section 6 with the same `--seed`.
4. Compare with the stored `results/` tables. Expect differences of a few thousandths from GPU nondeterminism and different library versions.

---

## 11. Troubleshooting (all seen so far)

| Symptom | Cause / fix |
|---|---|
| `report` prints "no fused folds yet" | no `fuse_fold*` files in that output folder (for example only `bay` and `time` ran). The tables are printed by the `fuse` step anyway. |
| New Kaggle version starts from nothing | normal; `/kaggle/working` is empty in each version. Keep one experiment per version. |
| Run killed mid-way (interactive session) | rerun the same cell; finished runs are skipped. |
| First epoch very slow | data being read from disk; later epochs about 12–16 s. |
| HF warning "unauthenticated requests" | harmless. |
| `MISSING decode_head…` load report | expected: the decoder head is new. |
| Epoch IoU jumps by ±0.02 between epochs | normal for small test sets; the best epoch on validation is kept. |
| `pull_results.py`: Kaggle download failed | token missing or wrong slug; check `kaggle kernels list --mine` and that the version is Complete. |
| Prediction charts `skipped` | predictions not pulled (`--predictions`) or cache not found (`CACHE_DIR`). |
| Notebook cell says `name 'glob' is not defined` | you ran a later cell alone; Run All. |
| `git push` rejected | someone (you) pushed first: `git pull --rebase origin main`, then push. Never force. |
| Tag push refused (403) from a cloud session | that session lacks permission; push tags from your own machine. |

---

## 12. Checklist

**Before a run**
- [ ] `nga_folds.csv` and the cache are the intended versions; Kaggle dataset version noted
- [ ] code committed and tagged (`CODE_TAG` set) or copied into the dataset
- [ ] `RUN` list is what you meant; new variants have a new `--tag`
- [ ] Accelerator GPU, Internet on, dataset attached
- [ ] interactive smoke test passed

**After a run**
- [ ] version status **Complete**; `pull_results.py … --version N` done
- [ ] analysis notebook: Run All, charts checked for sense
- [ ] environment values copied into section 1.2 (first time)
- [ ] results committed, tagged and pushed; log §12 updated
- [ ] findings and limits written in `docs/RESEARCH_LOG.md`
