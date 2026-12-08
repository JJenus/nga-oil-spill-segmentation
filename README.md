# NGA oil spill segmentation

Sentinel-1 oil spill segmentation for Nigerian coastal waters and the Niger Delta, using U-Net, DeepLabV3+ and SegFormer
(ImageNet-pretrained encoders), spatial cross-validation, weighted fusion and post-processing.

## Status

| Part | State |
|---|---|
| Spatial folds (`make_folds.py`) | Run on the real manifest; leak check passes |
| Cache prep (`prep_cache.py`) | Run on the real data: 1058 tiles cached (1.4 GB), 1 dropped for missing data (`2983_2016_11_18`), 4 with some invalid pixels |
| Training, fusion, report (`nga_train.py`) | Run on Kaggle GPUs on the real data: baseline (3 models x 5 folds), hold-outs (`bay`, `time`) and three SegFormer ablations. Results: `docs/RESEARCH_LOG.md` |
| Marine pre-training (stage 1) | Deferred (see [Roadmap](#roadmap)) |

## The data (NGA-Spill)

- 1058 image/mask pairs, 515 x 515 px, 10 m pixels, EPSG:32632, 60 acquisition dates (2015-05-28 to 2016-12-31).
- Images: 2 bands, float64, dB. Band 1 is very likely VV and band 2 VH (band 1 is higher on every tile; the files carry no band labels).
- Masks: int32, 0 = no oil, 1 = oil. Every tile contains oil. There are no look-alike labels.
- 486 distinct tile locations. Tiles sit on a touching ~5.14 km grid, and 287 locations appear on a single date only.
- Extent: 2.7-9.0 E, 3.5-6.3 N, i.e. the Nigerian coast and offshore, not Bayelsa alone (roughly 116 pairs fall in a rough Bayelsa box).
- Known problems: tiles `2983_2016_11_18` and `3022_2016_11_18` have large missing areas, `1939_2016_12_12` has a few thousand
  missing pixels, `3458_2015_11_17` is 515 x 514. 22 tiles have more than 50% of pixels labelled oil, 46 have less than 0.1%.
  See [Label review](#label-review).

The imagery is not in this repo. `nga_folds.csv` / `manifest.csv` are also left out (see `.gitignore`); regenerate them as below.

## Why the splits look like this

A random split would leak: the same location appears on many dates, adjacent tiles touch, and tiles from one date share
a scene. So:

- All dates of a tile ID go to the same fold. Tile locations are clustered into 40 spatial blocks, and the blocks are
  balanced into 5 folds.
- Around the held-out tiles, any other tile closer than 7.6 km (more than one tile diagonal) is dropped as a buffer.
  The script asserts that no test tile is within the buffer distance of a training tile.
- For fold k: test = fold k, validation = fold (k+1) mod 5 (used only for epoch selection, fusion weights, threshold and
  post-processing), train = the rest, minus buffer. Expect roughly 410-510 training pairs per fold.
- Extra experiments: `bay` (test on the Bayelsa box), `time` (train up to Oct 2016, test Dec 2016; tests time shift only,
  because many test locations also appear in training).
- Same-date tiles from different places can still land in different folds, which is a mild residual leak.

## Label review

From the three quick-look sheets (`ql_high_oil`, `ql_tiny_oil`, `ql_random`; VV with the mask outline in red):

- **Alignment is good.** Outlines follow the dark features, and ordinary tiles show clear slicks (e.g. `1732_2016_11_25`, `1044_2016_02_11`, `1734_2016_10_08`, `1041_2016_12_19`).
- **Large-oil tiles look like "all dark water", not slicks.** In the highest-oil tiles (`2719`, `2317`, `1827`, `1140`, `2686`, `2718`, ...) the outline mostly traces
  the land/water boundary, and the whole dark water body is labelled oil. This pattern fits a dark-area threshold on calm water, creeks or river mouths. SAR alone cannot prove it
  either way, so check these against NOSDRA / operator reports.
- **Missing labels exist.** `1836_2016_11_13` shows clear dark slick-like features but is labelled 0.00%. Dark features also remain unlabelled in `1996_2016_08_09`.
- **The ~46 tiles under 0.1% oil are effectively oil-free.** The red specks sit on tile edges, i.e. slivers of a spill that mostly lies in the neighbouring tile. They are a possible
  source of negatives, but they can also hide unlabelled slicks (see 1836), so do not treat them as clean negatives without review.

Why it matters: pooled pixel scores are dominated by the large-oil tiles. Tiles above 30% oil are 6% of the data (63 tiles) but hold 36.5% of all oil pixels (25-45% depending on fold); tiles
above 50% are 2% of the tiles and hold 17.6%. A model that learns "dark water = oil" would score well on pooled IoU without detecting slicks. So every fused result also reports
**IoU/tile** (mean of per-tile IoU) and **IoU<=30%** (pooled, large-oil test tiles removed). Quote those next to the pooled IoU. To test the effect on training, run the ablation
with `--max_train_oil 0.5 --tag _cap50`, which drops training tiles above 50% oil but leaves validation and test untouched.

## Repository layout

| File | Purpose | Where it runs |
|---|---|---|
| `make_folds.py` | `manifest.csv` -> `nga_folds.csv` (folds, buffers, roles) | local |
| `prep_cache.py` | tifs -> compact float16/uint8 cache + stats + quick-look sheets | local |
| `nga_train.py` | train / fuse / report / all | Kaggle (GPU) |

## Run book

The complete step-by-step run book (setup, data, cache, Kaggle, training, pulling results, charts, recording a run, versions and
troubleshooting) is in **[docs/RUNBOOK.md](docs/RUNBOOK.md)**. In short:

```bash
uv run --with-requirements requirements-local.txt python make_manifest.py NGA-Spill      # manifest.csv
uv run --with-requirements requirements-local.txt python make_folds.py manifest.csv      # nga_folds.csv
uv run --with-requirements requirements-local.txt python prep_cache.py --root . --folds nga_folds.csv --out cache --quicklook
# upload cache/ as the Kaggle dataset "nga-cache", import kaggle_runbook.ipynb, GPU + Internet on, Save & Run All
uv run --with-requirements requirements-local.txt python pull_results.py JJenus/nga-oil-spill-segmentation-experiments --version N
uv run --with-requirements requirements-local.txt jupyter lab                            # analysis_notebook.ipynb, Run All
```

## What the training script does

- **Input:** `vv3` copies VV into three channels (matches single-polarisation marine data). `vvvh` uses `[VV, VH, VV-VH]`.
  Values are clipped to the 0.5/99.5 percentiles from `nga_stats.json`, scaled to 0-1, then ImageNet-normalised.
- **Sampling:** random 384 px crops, half forced to contain oil; flips and 90-degree rotations; per-tile weights of 1/sqrt(count) so
  frequent locations do not dominate.
- **Augmentation:** random dB offset (+-1.5 dB) and extra multiplicative gamma speckle on 30% of samples.
- **Optimisation:** Dice + BCE (invalid pixels ignored), AdamW, cosine schedule with warm-up, mixed precision, encoder frozen for 2 epochs
  then trained at 0.3x the decoder learning rate, early stopping on validation IoU (patience 8).
- **Models:** `smp.Unet` and `smp.DeepLabV3Plus` with a ResNet34 encoder; SegFormer-B1 (`nvidia/mit-b1`) from Hugging Face.
- **Evaluation:** full tile reflect-padded to 544, horizontal-flip test-time augmentation, cropped back to 515.
- **Fusion:** on the validation fold, weights are searched on a 0.1 grid, then the threshold; post-processing (3x3 opening, minimum
  component area) is chosen the same way. Scores are computed on the test fold only.
- **Metrics:** pooled-pixel IoU, F1 (identical to Dice at pixel level, so reported once), precision, recall. The final method also gets a 95%
  interval from resampling spatial blocks.

Outputs per run in `runs/<exp>_<model>_<input><tag>/`: `best.pt`, `log.csv`, `val_probs.npy`, `test_probs.npy` (uint8, probability x 255),
`done.json`. Fusion writes `runs/fuse_<exp>_<input><tag>.json`.

## Reading the results

- Compare each model alone, the plain average, and `weighted` / `weighted+post` in the report. Report the mean and SD across the five folds, not one fold.
- Columns: `iou`, `f1` (= Dice), `precision`, `recall` are pooled over pixels. `iou_img` is the mean of per-tile IoU. `iou_le30` is pooled IoU on test tiles with at most 30% oil.
  If `iou` is much higher than `iou_img` / `iou_le30`, the model is mostly scoring on the large dark-water tiles.
- A drop on `bay` or `time` relative to the CV folds is a finding about generalisation, not an error.
- Because every training tile contains oil, false positives on oil-free water are **not measured** by this data. Do not claim
  look-alike rejection from these numbers. Either add oil-free tiles (below) or use marine look-alike images as a proxy.

## Troubleshooting

| Symptom | Fix |
|---|---|
| Weight download errors on Kaggle | Turn Internet on in the notebook settings |
| CUDA out of memory | `--bs 4` and/or `--crop 320` |
| Slow data loading | `--workers 4`; use `--workers 0` if worker processes crash |
| `rasterio` will not install locally (Termux, ARM, musl) | Run `prep_cache.py` on Kaggle or another x86_64 Linux machine instead |
| Session killed mid-run | Run the same command; finished runs are skipped |
| SegFormer unstable | Lower `--lr` (default 1.5e-4 for SegFormer, 3e-4 for the others) |
| `no fused folds yet` from `report` | Run `fuse --exp foldK` or `all` first |

## Roadmap

1. Run the baseline above and read the quick-look sheets.
2. Stage 1 marine pre-training (Trujillo et al. Sentinel-1 set is 2048 x 2048 x 2 dB with VV/VH and binary masks, 40.7 GB for Part I;
   the Peruvian set is small, VV only, 8-bit). Start Delta runs from the result with `--init <checkpoint>`.
3. Oil-free Delta tiles: Sentinel-1 scenes from dates with no reported spill, added as all-zero masks, to measure false positives.
4. Link detections to infrastructure for the risk step.

## Data sources and licences

- Trujillo-Acatitla et al., Sentinel-1 SAR oil spill dataset, Zenodo (CC BY 4.0): <https://zenodo.org/records/8346860>
- Juarez et al., Peruvian coastal Sentinel-1 oil spill dataset, IEEE DataPort: <https://ieee-dataport.org/documents/peruvian-coastal-sentinel-1-sar-oil-spill-segmentation-dataset>
- NGA-Spill: record its source and licence here before sharing results.


## Research notes
- [docs/RESEARCH_LOG.md](docs/RESEARCH_LOG.md): data, method, results, findings, limitations, decisions (reporting only)
- [docs/ENVIRONMENT.md](docs/ENVIRONMENT.md): how run environments are recorded
- [docs/NEXT_STEPS.md](docs/NEXT_STEPS.md): working list, kept apart from the log
- [docs/GLOSSARY.md](docs/GLOSSARY.md): every term explained
- `analysis_notebook.ipynb`: rebuilds the tables and draws all charts at runtime (no images are stored in the repo)

## Pulling results from Kaggle
```
uv run --with kaggle --with pandas python pull_results.py <owner>/<notebook-slug> [--version N]
```
Fetches only the small result files into `results/pulled/` and rebuilds `results/*.csv`. Needs a Kaggle API token (`~/.kaggle/kaggle.json`). `--from-dir` works with a folder downloaded by hand.

## Data source
NGA-Spill, Zenodo DOI 10.5281/zenodo.20111599, CC BY 4.0. Cite the record when using results. Details: docs/RESEARCH_LOG.md section 3.4.

## Label audit and robustness
- `python analysis/audit_candidates.py nga_folds.csv` -> `results/label_audit_candidates.csv` (pairs whose labels deserve a look)
- `python analysis/rescore.py --cache <cache> --runs results/pulled_heavy/<label> --exp bay` re-scores without doubtful tiles (needs `pull_results.py --predictions`)
- Both also run from `analysis_notebook.ipynb`.

## Code versions of each Kaggle run (git tags)
| Tag | Commit | What ran |
|---|---|---|
| `kaggle-baseline` | 9929bd3 | 3 models x 5 folds (logs in `results/raw_logs/baseline_*.txt`) |
| `kaggle-A-holdouts` | 0b1e519 | Kaggle **version 2**: `bay` and `time`, 3 models (version 1 is the automatic run Kaggle starts on import, which fails) |
| `kaggle-B-ablations` | 0b1e519 | Kaggle **version 3**: SegFormer `cap50`, `vvvh`, `scratch` (same code as A; only the `RUN` list in the notebook differs) |

```
git checkout kaggle-A-holdouts      # code exactly as it was for that run
git checkout main                   # back to the latest
```
The tags were set from commit times and the notebook history, not from a record kept by Kaggle, so if you uploaded something different, move a tag with `git tag -f -a <tag> <commit>` and `git push -f origin <tag>`.

**From the next run on**, every `runs/*/done.json` stores `env.nga_train_blob_sha1`, a fingerprint of the `nga_train.py` that ran. Find its commit with
```
git log --all --find-object=<hash> -- nga_train.py
```
Tag each future Kaggle version when you start it, e.g. `git tag -a kaggle-v5-fold0-env -m "..." && git push origin --tags`.
