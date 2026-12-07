# Run book: from raw data to charts

One path, in order. Every command is copy-paste. Where a step runs is marked **[local]** (your Linux machine) or **[Kaggle]**.

```
 Zenodo zip ─► manifest ─► folds ─► cache ─► Kaggle dataset ─► Kaggle notebook (train) ─► pull results ─► analysis notebook ─► tag + log
  [local]      [local]     [local]  [local]    [local→Kaggle]      [Kaggle GPU]            [local]          [local]            [local]
```

Contents: 1 Versions · 2 One-time setup · 3 Data → cache · **4 What happens to the images (preprocessing, and why)** · 5 Kaggle dataset · 6 Kaggle notebook · 7 Experiments · 8 Pull results · 9 Analysis notebook · 10 Record the run · 11 Reproduce an old run · 12 Troubleshooting · 13 Checklist

Each step says **What** is done, **Why**, the **Command**, and what to **Expect**.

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

### Step 3.1 Get NGA-Spill
**What:** download the dataset zip from Zenodo (DOI 10.5281/zenodo.20111599) and unzip it so each date folder holds `images/*.tif` and `masks/*.tif`:
```
NGA-Spill/<date>/images/<tile>_<date>.tif
NGA-Spill/<date>/masks/<tile>_<date>.tif
```
**Why:** it is the only labelled Niger Delta Sentinel-1 data we have (1058 pairs, about 4.5 GB). Licence CC BY 4.0: credit the record.

### Step 3.2 Manifest
**What:** `make_manifest.py` opens every image and mask and records path, date, tile ID, centre longitude/latitude, band count, size, number of non-finite pixels, oil fraction, and the mean of each band.
**Why:** later steps need a table of every pair (to build folds, to flag broken files, to study label statistics) without re-reading 4.5 GB.
```bash
uv run --with-requirements requirements-local.txt python make_manifest.py NGA-Spill
```
**Expect:** writes `manifest.csv`; the summary shows `files 1058 | crs {'EPSG:32632'} | bands {2}` and mask values `[0, 1]`. It also prints the problem files (two tiles with large missing areas, one 515×514 tile).

### Step 3.3 Folds
**What:** `make_folds.py` assigns every tile **location** to one of 5 folds using 40 spatial blocks (KMeans on coordinates, balanced), marks a 7.6 km buffer of unused tiles around each held-out set, and defines two extra hold-outs: `bay` (Bayelsa box) and `time` (train up to Oct 2016, test Dec 2016).
**Why:** the same place appears on many dates and neighbouring tiles touch. A random split would put near-copies in train and test and inflate the scores. All dates of one place stay together, and the buffer removes touching neighbours.
```bash
uv run --with-requirements requirements-local.txt python make_folds.py manifest.csv
```
**Expect:** writes `nga_folds.csv`; 486 tiles, 1058 pairs, five folds of about 211 pairs, and the line `checked: min km between any test and train tile >= buffer for every fold`. This small file **is committed to git** (the charts need it). It is seeded, so rerunning with the pinned versions gives the same file (a different scikit-learn can change the clustering, so compare before replacing it).

### Step 3.4 Cache
**What:** `prep_cache.py` reads every tif once and writes four compact files (details of the processing in section 4).
**Why:** the raw data is 4.5 GB of float64 and one tif per pair. The cache is 1.4 GB, loads in one read, and the Kaggle upload is smaller and faster.
```bash
uv run --with-requirements requirements-local.txt python prep_cache.py --root . --folds nga_folds.csv --out cache --quicklook
```
**Expect:** `1 tile dropped (2983_2016_11_18)`, 4 tiles with some invalid pixels, clip ranges printed (VV −29.4 to −5.2 dB, VH −38.1 to −11.9, VV−VH 1.4 to 18.8), `cache/` about 1.4 GB: `nga_images.npy`, `nga_masks.npy`, `nga_meta.csv`, `nga_stats.json`, `ql_*.png`.

### Step 3.5 Look at the quick-look sheets
**What:** open the three `ql_*.png` (the most-oil tiles, the least-oil tiles, 12 random tiles; red outline = mask).
**Why:** it is the cheapest check that masks and images line up and that the labels mean what you think. See the README label review for what to expect.

---

## 4. What happens to the images (preprocessing, and why)

Two stages: **once, offline** (`prep_cache.py`) and **every time, at run time** (`nga_train.py`). The images are used as the dataset provides them: **we did not re-calibrate, speckle-filter, terrain-correct, resample or re-project anything.** The calibration and processing done by the dataset authors is undocumented (see the research log §3.4).

### 4.1 Offline, in `prep_cache.py`
| Step | What is done | Why |
|---|---|---|
| Read | image (2 bands, dB) and mask (0/1) per pair | band 1 treated as VV and band 2 as VH (inferred, not labelled in the files) |
| Pad to 515 × 515 | one tile is 515 × 514; the missing strip is padded and marked invalid | every tile must have the same shape to be stored in one array |
| Find invalid pixels | any pixel with a non-finite value in either band | nodata would break the maths |
| Fill invalid pixels | filled with the tile's median backscatter | keeps the image numerically clean without making an artificial edge |
| Mask invalid pixels as 255 | the mask is set to 255 there | the loss and the scores skip 255, so filled pixels never count as right or wrong |
| Drop mostly-empty tiles | tiles with under 50% valid pixels are excluded (`use = False`); only `2983_2016_11_18` | too little real image to learn or be scored on |
| Store as float16 | images saved as 16-bit floats | half the size; dB values to about 0.01 dB are enough |
| Clip ranges | for VV, VH and VV−VH, the 0.5th and 99.5th percentile over all valid pixels (every 7th pixel) saved in `nga_stats.json` | robust min and max that ignore a few extreme bright and dark pixels |
| Quick-look sheets | contact sheets with mask outlines | a human check of label quality |

### 4.2 At run time, in `nga_train.py`
| Step | What is done | Why |
|---|---|---|
| Clip and scale | each band clipped to its range from `nga_stats.json`, then scaled to 0–1 | the networks expect a small, fixed value range; clipping stops outliers dominating |
| Make 3 channels | **`vv3`** (default): VV copied into three channels. **`vvvh`**: [VV, VH, VV−VH] | the pretrained encoders expect RGB. `vv3` adds no new information; `vvvh` tests whether VH helps |
| ImageNet normalisation | subtract ImageNet mean, divide by ImageNet standard deviation | the pretrained weights were learned on images normalised this way |
| Random crops | 384 × 384 crops; half are forced to contain oil | oil is a minority of pixels; guaranteeing oil in half the crops fixes the imbalance |
| Flips and 90° rotations | random | a slick has no fixed orientation; more variety from the same data |
| dB offset | add a random ±1.5 dB to the whole tile | imitates calibration and wind-level differences between scenes |
| Speckle noise (30% of samples) | multiply by random gamma noise with 8–40 looks | imitates radar speckle, the main nuisance in SAR |
| Sample weights | tiles drawn with weight 1/√(times that location appears) | places seen on many dates would otherwise dominate |
| For prediction: pad 515 → 544 | reflection padding | models need a size divisible by 32; reflection avoids a false border |
| Flip test-time augmentation | predict the image and its mirror, average | steadier predictions at small cost |

What the augmentations and class balancing do is explained at more length in the research log §6 and the glossary.

---

## 5. Kaggle dataset  [local → Kaggle, once per data change]

**What:** upload `cache/` as a private Kaggle dataset. **Why:** Kaggle notebooks cannot see your computer; a dataset is how the 1.4 GB of prepared data reaches the GPU session, and it can be attached to any number of runs.

The notebook finds the data by searching for `nga_meta.csv`, so the dataset name does not matter, but the notebook assumes it is private and called `nga-cache`.

**Web:** Kaggle → Datasets → New Dataset → drag the files of `cache/` (not the folder itself) → title `nga-cache` → Private → Create.

**CLI (same result):**
```bash
cp nga_train.py cache/            # only needed for the "script inside the dataset" mode (see 6.3)
uv run --with-requirements requirements-local.txt kaggle datasets init -p cache      # then edit dataset-metadata.json: id "JJenus/nga-cache", title "nga-cache"
uv run --with-requirements requirements-local.txt kaggle datasets create -p cache -r zip
# later changes:  kaggle datasets version -p cache -m "what changed" -r zip
```
Do not commit `cache/` or `dataset-metadata.json` with your Kaggle username changed unless you mean to.

---

## 6. Kaggle notebook  [Kaggle]

**What:** a Kaggle notebook that trains and evaluates the models on a free GPU. **Why:** training needs a GPU (about 12–16 s per epoch here; far slower on a laptop CPU), and a saved "version" keeps the code, the log and the outputs together.

### 6.1 Create it once
1. Kaggle → Code → New Notebook → File → **Import Notebook** → upload `kaggle_runbook.ipynb`.
2. Title it **`nga-oil-spill-segmentation-experiments`** (its URL slug is what `pull_results.py` uses).
3. Right panel → **Session options / Notebook options**:
   - Accelerator: **GPU** (T4 or P100; the script uses one GPU)
   - Internet: **On** (pretrained weights)
   - Persistence: not needed
4. Right panel → **Add Input** → your `nga-cache` dataset.

### 6.2 Interactive test first (minutes)
Edit the `RUN` list in the "Ablations and hold-outs" cell to a tiny job, or run the smoke test from the README (`--epochs 3`, one model). Press Run All and watch for: GPU line printed, versions printed, `fold0_unet_vv3: train 456 val 212 test 210 device cuda`, then per-epoch lines. If this works, the long run will. Epoch time should be about 12–16 s once data is read (the first epoch of a session is slower).

### 6.3 Which code runs
Two modes, set by `CODE_TAG` in the first code cell:
- `CODE_TAG = None` (default): uses `nga_train.py` **inside the dataset**. Copy the current file into the dataset and bump the dataset version whenever the code changes. Easy to forget.
- `CODE_TAG = 'kaggle-v5-whatever'`: clones that git tag from GitHub (repo is public) and runs exactly that code. Needs Internet on and the tag pushed. **Recommended**, because the tag then identifies the code of the run.

### 6.4 The real run (a "version")
1. Set `RUN` in the experiments cell (section 7).
2. Top right **Save Version** → **Save & Run All (Commit)** → Create. It runs in the background; you can close the tab.
3. The Versions panel shows the number (v1, v2, …), status and log. Write down which version is which experiment (section 10).
   - **Version 1 is created automatically when you import the notebook.** Kaggle runs it at once, before the dataset, GPU and Internet are set up, so it fails or ends incomplete. That is expected: ignore it, but it uses up number 1. In this project the first real run was therefore **version 2 (hold-outs, "A") and the next was version 3 (ablations, "B")**. Pull results by these numbers.
4. Queue times vary (an hour or more at busy times). Check your remaining weekly GPU quota on Kaggle's profile or Settings page; limits change, so read the current figure there.
5. A new version starts with an **empty** `/kaggle/working`; finished runs are skipped only inside one session. So do not split one experiment over two versions.

---

## 7. Experiments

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

## 8. Pull results  [local]

**What:** download the small result files (and optionally the saved predictions) of a finished Kaggle version into the repo. **Why:** results stay in version control and the analysis is repeatable from files instead of copied terminal text.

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

## 9. Analysis notebook  [local]

**What:** one notebook that rebuilds the tables and draws every chart. **Why:** charts are generated from the stored results each time, so they can never disagree with the numbers.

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

## 10. Record the run  [local]

**What:** commit the results and tag the code of each Kaggle version. **Why:** months later you can see which code and settings produced which numbers.

Every Kaggle version should be traceable. Do this once per version:
```bash
git add results/pulled results/*.csv
git commit -m "Results: Kaggle v<N> (<what it tested>)"
git tag -a kaggle-v<N>-<what> -m "Kaggle v<N>: <what>, code as run"      # tag the code that ran (see 6.3)
git push origin main --tags
```
Then add a row to the experiment register in `docs/RESEARCH_LOG.md` §12 (date, what, version number, tag) and copy the environment values into section 1.2 of this file the first time.

**Tag before you run**, not after, if you use `CODE_TAG`: `git tag -a kaggle-v5-… -m "…" && git push origin kaggle-v5-…`.

Tags so far: `kaggle-baseline` → 9929bd3 (earlier notebook), `kaggle-A-holdouts` = Kaggle version 2 and `kaggle-B-ablations` = Kaggle version 3, both → 0b1e519 (see README for how they were derived).

---

## 11. Reproduce an old run

1. Find the code: `git checkout <tag>` (or, from a `done.json` with `env.nga_train_blob_sha1`: `git log --all --find-object=<hash> -- nga_train.py`).
2. Use the same data: the cache is deterministic from `nga_folds.csv` and the NGA-Spill zip (`prep_cache.py` uses fixed seeds); keep the same dataset version on Kaggle.
3. Run the same command from the table in section 7 with the same `--seed`.
4. Compare with the stored `results/` tables. Expect differences of a few thousandths from GPU nondeterminism and different library versions.

---

## 12. Troubleshooting (all seen so far)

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

## 13. Checklist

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
