# Research log: oil-spill segmentation in the Niger Delta (Sentinel-1)

Last updated 2026-12-04
Terms are explained in [GLOSSARY.md](GLOSSARY.md). How to read each chart: §13. Charts are not stored in the repo: run `analysis_notebook.ipynb` and it draws them from the results tables.

---

## 1. Summary (read this first)

| Question | Answer so far |
|---|---|
| Can three ImageNet-pretrained models segment oil on this data? | Yes. Pooled IoU 0.82–0.85 on tiles from places the model never saw (5-fold spatial CV). |
| Which model is best? | SegFormer-B1 on pooled IoU (0.852). A weighted fusion of the three is best on the "ordinary tiles" measures (0.827 on ≤30% oil, 0.752 per tile). |
| Does it hold on new places and new dates? | Bayelsa box hold-out 0.850, Dec 2016 hold-out 0.859 (weighted fusion). Same range as the CV. |
| What matters? | ImageNet pre-training (+0.041 pooled IoU, better in 5/5 folds). Nothing else tested made a measurable difference. |
| What can we not claim? | That false alarms are low. There are no oil-free or look-alike tiles, so false-positive behaviour is untested. See 9. |
| Biggest risk | Label quality and provenance of the dataset (3.3, 9). |

---

## 2. Objective and scope

Detect and outline oil on Sentinel-1 radar images of the Niger Delta using three segmentation models (U-Net, DeepLabV3+, SegFormer) initialised from ImageNet weights, and compare them fairly. All training runs on Kaggle GPUs. No labels were drawn by us.

Note: objective (a) in the proposal mentions "ground photographs". The data used here is satellite radar only, so that sentence no longer matches the work and should be reworded.

---

## 3. Data

### 3.1 Source and size
| Item | Value |
|---|---|
| Name | NGA-Spill |
| Source | Zenodo record 20111599, DOI 10.5281/zenodo.20111599 (all versions: 10.5281/zenodo.20111598), published 2026-05-10 |
| Licence | CC BY 4.0: free to use, **attribution required** (cite the record) |
| Provenance details | See 3.4. Taken from a colleague-agent's read of the Zenodo/DataCite metadata; **I could not open the record myself, so check it on the Zenodo page before citing** |
| Labelling method | **Still not documented** (no paper, no working code repository, 3.4) |
| Pairs | 1058 image + mask (1057 used; `2983_2016_11_18` dropped, under 50% valid pixels) |
| Tile size | 515 × 515 pixels, 10 m pixels (about 5.1 km square) |
| Bands | 2, VV and VH per the Zenodo description, in dB. Which band is which is still inferred (band 1 is brighter on every tile); the files carry no band names |
| Mask | 0 = no oil, 1 = oil. No "look-alike" or "land" class |
| Locations | 486 distinct tile locations on a touching grid; lon 2.7–9.0 °E, lat 3.5–6.3 °N |
| Dates | 60 dates, 2015-05-28 to 2016-12-31 |
| Repeat coverage | 287 locations appear once; 12 appear on ≥10 dates; maximum 26 dates |
| Oil share per tile | mean 8.0%, median 3.5% |

### 3.2 Preprocessing (`prep_cache.py`)
- Images stored as float16 in one array, so a whole run reads one file.
- Invalid pixels (nodata) are filled with the tile median and marked 255 in the mask so the loss ignores them. 4 tiles had some invalid pixels.
- Values clipped to VV (−29.4, −5.2) dB and VH (−38.1, −11.9) dB, and VV−VH (1.4, 18.8) dB, then scaled to 0–1 range per band.
- Two input modes: `vv3` = VV copied into three channels; `vvvh` = [VV, VH, VV−VH]. Three channels are needed because the pretrained models expect RGB.

### 3.3 Label review (what we saw, what it means)
- **Some tiles are almost all "oil".** 22 tiles are above 50% oil and 63 above 30%. In the quick-look images these look like large dark-water areas rather than slicks. Tiles above 30% hold 36.5% of all oil pixels; above 50%, 17.6%.
- **Some slicks are unlabelled** (example `1836_2016_11_13`).
- **46 tiles have under 0.1% oil**: effectively empty edge slivers.
- The labels may be threshold-derived (dark pixel = oil). If so, the model may be learning "dark water", not "oil". We cannot rule this out without the source.
- Consequence: pooled IoU is dominated by a few huge tiles. We therefore always also report the per-tile mean and the ≤30% score.

### 3.4 Provenance (from the Zenodo record)
- Title: *NGA-Spill: Sentinel-1 SAR Oil Spill Image Dataset*. Sentinel-1 image/mask patches, Niger Delta, 2015–2016, VV/VH, 10 m, EPSG:32632, binary masks (0/1), described as for deep-learning training.
- Authors/contributors as listed: Lukumon Olaitan Lateef (data curator), Oualid Yahia, Adenike Akinsemolu, Dalin Jiang, Morgan David Simpson, Sodiq Abayomi Ajadi, Evangelos Spyrakos, Armando Marino, Elizabeth C. Atwood, and Harriet Wilson (project leader). Institutions in the record are mainly University of Stirling (EPOS), with PML, SEPA and others.
- No linked paper, funding reference or related dataset. The record's code-repository field points to `github.com/Surv-Lukmon/spillsense`, which returns 404 (no public repo).
- What this settles: who to ask and how to cite. What it does **not** settle: how the masks were made (manual, threshold, or model-assisted), how the images were calibrated and cropped, and which dates were chosen. Those are the questions to send to the data curator.
- Suggested citation: Lateef, L. O. et al. (2026). *NGA-Spill: Sentinel-1 SAR Oil Spill Image Dataset* (Zenodo). https://doi.org/10.5281/zenodo.20111599. Confirm the exact author order on the record.

---

## 4. Evaluation design (leak-free)

Neighbouring tiles and repeat dates of the same place look nearly identical, so a random split would inflate scores. Design in `make_folds.py`:

- A tile location is one unit: all its dates go to the same side.
- Locations are grouped into 40 spatial blocks (KMeans on coordinates), balanced into 5 folds.
- A buffer of 7.6 km is left unused between train and test (the script asserts none is closer).
- Fold k: test = fold k, validation = fold (k+1) mod 5, train = the rest minus the buffer.
- Extra hold-outs: **bay** (Bayelsa box, lat 4.2–5.4, lon 5.3–6.7; 116 test pairs) and **time** (train ≤ Oct 2016, test Dec 2016; 134 test pairs).
- Thresholds, fusion weights and post-processing are chosen on the validation fold only; the test fold is scored once.

Known gaps: the same *date* can appear in train and test (different places), 60 of 119 Dec-2016 test tiles also exist earlier in training (so "time" tests time shift only), and the Bayelsa box includes coastal water, so it does not prove performance in swamp/mangrove.

---

## 5. Models

| Model | Library | Encoder | Parameters | Pretrained on |
|---|---|---|---|---|
| U-Net | segmentation_models_pytorch | ResNet-34 | 24.4 M | ImageNet |
| DeepLabV3+ | segmentation_models_pytorch | ResNet-34 | 22.4 M | ImageNet |
| SegFormer-B1 | HuggingFace `nvidia/mit-b1`, 1 output class | MiT-B1 | 13.7 M | ImageNet |

Each outputs a probability of oil per pixel. The new decoder heads start random; the HF load report listing "MISSING decode_head…" is expected.

**Fusion**: weighted average of the three probability maps; weights from a 0.1-step grid on the validation fold. Horizontal-flip test-time augmentation is used. Tiles are padded 515→544 (reflection) for inference.

---

## 6. Training configuration

| Setting | Value | Why |
|---|---|---|
| Epochs / early stop | 25 / patience 8 on validation IoU | |
| Batch / crop | 8 / 384×384 random crops | memory; crops give more variety |
| Optimiser | AdamW, lr 3e-4 (SegFormer 1.5e-4), weight decay 1e-4 | |
| Encoder lr | ×0.3 of the head's | protect pretrained features |
| Encoder frozen | first 2 epochs | let the random head settle first |
| Schedule | 100-step warm-up, then cosine decay | |
| Precision | mixed (fp16) | speed |
| **Loss** | masked BCE + soft Dice | BCE gives stable gradients; Dice counters the few-oil-pixels imbalance |
| **Class balance** | half of the crops are forced to contain oil; tiles sampled with weight 1/√(times that location appears); **no** pos_weight | repeated locations would otherwise dominate; forced-oil crops fix the imbalance without distorting probabilities |
| Augmentation | flips, 90° rotations, brightness offset ±1.5 dB, speckle noise (p = 0.3) | speckle is the main nuisance in radar |
| Seeds | one per run | see 9 |

Speed: about 12–16 s per epoch once data is read; the first epoch of a session is slow. Six runs took about 36 min.

---

## 7. Results

All scores are on test data only. IoU = overlap measure (higher is better). "Pooled" counts every pixel together; "per tile" averages tile scores; "≤30%" excludes tiles that are mostly oil.

### 7.1 Five-fold spatial CV, mean of the 5 test folds
| Method | Pooled IoU | IoU per tile | IoU ≤30% oil |
|---|---|---|---|
| U-Net | 0.823 | 0.728 | 0.807 |
| DeepLabV3+ | 0.834 | 0.727 | 0.811 |
| SegFormer | **0.852** | 0.747 | 0.821 |
| Average of 3 | 0.844 | 0.748 | 0.825 |
| Weighted fusion | 0.848 | **0.752** | **0.827** |

Fold-to-fold spread (SD) is about 0.013–0.018. Differences smaller than that are not evidence.

Pooled IoU per fold, weighted fusion: 0.860, 0.852, 0.838, 0.864, 0.829.

### 7.2 Hold-outs (weighted fusion unless stated)
| Hold-out | Pooled | Per tile | ≤30% | Note |
|---|---|---|---|---|
| Bayelsa box | 0.850 | 0.712 | 0.819 | SegFormer alone 0.852; U-Net alone only 0.764 |
| Dec 2016 | 0.859 | 0.759 | 0.821 | precision 0.953, recall 0.896 |

### 7.3 Ablations (SegFormer, 5 folds, change vs baseline SegFormer)
| Change | Pooled IoU | Per tile | ≤30% | Better in folds |
|---|---|---|---|---|
| Baseline (VV×3, ImageNet, all tiles) | 0.852 | 0.747 | 0.821 | – |
| Drop training tiles above 50% oil | 0.852 (−0.000) | 0.748 (+0.001) | 0.821 (−0.001) | 2/5 |
| Input VV, VH, VV−VH | 0.856 (+0.004) | 0.747 (+0.000) | 0.823 (+0.001) | 4/5 pooled, 2/5 ≤30% |
| **No ImageNet weights** (random start) | 0.810 (**−0.041**) | 0.692 (**−0.054**) | 0.778 (**−0.043**) | 0/5 |

---

## 8. Findings

1. **Pretraining helps clearly.** Removing ImageNet weights costs 0.04–0.05 IoU in every fold. This is the one effect larger than the noise. It supports the proposal's transfer-learning claim, even though ImageNet is not radar data.
2. **Fusion's benefit is real but small.** It beats the best single model on ≤30% in 7/7 evaluations and per tile in 6/7, but on pooled IoU only in 5/7 (not fold 2 and Bayelsa). Its main value is robustness, not a higher peak.
3. **Model ranking changes with the test set.** SegFormer leads in CV and on Bayelsa; U-Net is as good on Dec 2016 but poor on Bayelsa. A single "best model" claim would be fragile.
4. **Big-oil tiles are not distorting training.** Dropping them changes nothing (−0.0002).
5. **Adding VH is inconclusive.** +0.004 pooled is well inside the fold spread, and per-tile does not move.
6. **Post-processing hurts slightly** (per-tile −0.008 on average); dropped from the final method. Fusion weights are stable (SegFormer 0.4–0.6, U-Net 0.1–0.4, DeepLabV3+ 0.2–0.3).
7. **Per-tile scores are lower than pooled** (0.75 vs 0.85): the models do worse on small slicks. Pooled IoU flatters.
8. **Training is stable** with the first ~5 epochs doing most of the work; validation IoU fluctuates ±0.02 epoch to epoch on some folds (fold 3 most), so single-epoch picks are noisy.

### 8b. Visual review of the prediction galleries (2026-12-04, Bayelsa box and Dec 2016, weighted fusion)
Looked at the 6 tiles per experiment in P1 (2 worst, 2 median, 2 best). This is a handful of tiles, so these are leads to check, not conclusions.
- **Best and median tiles: boundaries match closely**, including thin linear slicks in Dec 2016 (IoU 0.82–0.95). Remaining errors are a thin rim along the edge, which is what label-drawing differences look like.
- **Several "oil" labels look like dark water, not slicks.** Tile 2686 on 2016-02-16 is labelled 73% oil and the label follows the edge of a large calm/dark area; tile 1577 on 2015-10-07 has a sharp-edged rectangular dark patch labelled as oil. The model reproduces these edges with IoU 0.96–0.97, so on such tiles the score measures "outline the dark region" more than "find oil". This supports limitation 3.
- **The two worst Bayelsa tiles are one location (2687) on two dates**, both with labels along a dark strip at the image edge next to bright land/vegetation. The model barely predicts it (IoU 0.14 and 0.23). The same shape on dates months apart suggests a permanent dark feature (water body or shoreline) rather than a slick. Needs a check against the other dates of that tile and an optical/NOSDRA check.
- **Worst Dec-2016 tiles are ambiguity, not blunders.** 1626 (IoU 0.40): the model outlines more of a dark area than the label does. 3207 (IoU 0.42): faint dotted trail where the label itself is sparse.
- **Reading**: the headline IoU is probably a mix of true slick segmentation (good in Dec 2016) and dark-region delineation (Bayelsa/coastal tiles). Recommended audit list: 2687 (all 7 dates), 2686_2016_02_16, 1577_2015_10_07, 1626_2016_12_19, plus the 22 tiles above 50% oil.

### 8c. Label-audit candidates from the data alone (2026-12-06)
`analysis/audit_candidates.py` flags pairs with a reason to be looked at (it uses only `nga_folds.csv`; no images). Output: `results/label_audit_candidates.csv`.
| Flag | Rule | Pairs |
|---|---|---|
| big_oil | more than 50% labelled oil | 22 |
| dark_scene | whole image among the darkest 10% (mean VV ≤ −21.1 dB) and ≥20% labelled oil | 55 |
| persistent | location seen on ≥4 dates and every date has ≥2% oil | 48 |
| seen | spotted by eye in the galleries (§8b) | 5 |
In total 106 pairs are flagged and 21 carry two or more flags; the flagged pairs hold 38.5% of all labelled oil by share. Tile `2686_2016_02_16` is flagged three ways, which agrees with what the gallery showed.
- **Oil is concentrated in a few dates.** The 5 dates with the most oil hold 45% of all labelled oil but only 26% of the pairs, and on 2016-01-23 and 2016-12-19 about one tile in five is more than 30% oil. Several neighbouring tiles of one scene being "mostly oil" fits either one very large event or scene-wide dark conditions (calm water). The labels cannot tell these apart; the curator can.
- **Consequence for validation:** the same date appears in train and test (limitation 6), so date-level dark conditions can leak. A date-grouped fold design would remove it.
- The heuristics are cheap screens. A flagged pair is not a bad label, and an unflagged pair is not a good one.

### 8d. Robustness re-scoring (tool ready, needs your data)
`analysis/rescore.py` re-scores the saved predictions with doubtful tiles left out of the *scoring* (tiles above 50% oil, above 30%, audit-flagged) and reports false alarms on tiles with essentially no oil (under 0.1%). It also runs from the last notebook cells. It was tested on synthetic data only; **no real numbers yet** because the predictions and the cache are on your machine. How to read it: if IoU barely moves when the doubtful tiles are removed, the headline is robust; if it falls a lot, those tiles were flattering it. Caveat for the false-alarm figures: most near-empty tiles in this dataset are edge slivers, so a low false-alarm count there is weak evidence and does not replace oil-free scenes (§11).

---

## 9. Limitations and threats to validity

| # | Limitation | Effect | Fix |
|---|---|---|---|
| 1 | Source and licence now known (3.4), but labelling method and preprocessing are undocumented | Cannot judge label truth; cannot rebuild matching negative tiles | Email the data curator (ORCID in the record) with the specific questions in 3.4 |
| 2 | No oil-free or look-alike tiles | False-alarm rate untested; dark water, wind-calm areas, algae may be flagged as oil | Build negative tiles from the same locations on dates with no reported spill (11) |
| 3 | Labels may be threshold-derived | Model may learn "dark = oil"; scores would then mean agreement with a rule | Audit tiles against NOSDRA spill reports / optical imagery |
| 4 | Large "all dark water" tiles and some unlabelled slicks | Noisy metric on those tiles | Report ≤30% and per-tile (done); audit top 22 tiles |
| 5 | One seed per setting; 5 folds; no significance tests | Differences under ~0.015 IoU are not reliable | Repeat the final configuration with 3–5 seeds |
| 6 | Same dates occur in train and test | Slight optimism | Report the time hold-out (done); consider date-grouped folds |
| 7 | Validation fold is used to pick thresholds, weights, early stop | Mild optimism on test | Acceptable; test fold is untouched |
| 8 | Band order is inferred (record says VV/VH, not which is band 1) | The `vvvh` result could be mislabelled | Confirm with the curator |
| 9 | ImageNet pre-training, not SAR | Likely leaves some accuracy unused | Marine/SAR pretraining (deferred) |
| 10 | "Bayelsa box" includes coastal water | Not proof for swamp/mangrove | Select inland tiles using a land mask |
| 11 | Pixel IoU says nothing about *detecting* a spill | Operational usefulness untested | Add detection-level metrics (did we find the slick at all?) |

---

## 10. Decisions taken

- Spatial, buffered folds instead of random splits.
- Keep all training tiles (cap at 50% oil changes nothing).
- No `pos_weight`; forced-oil crops + Dice instead.
- Final method = weighted fusion with weights chosen on validation; **no post-processing**.
- Default input `vv3` (the `vvvh` gain is not distinguishable from noise).
- Marine pretraining (Trujillo 40.7 GB, Peruvian) **deferred**: baseline is already strong, and the real gap is false-positive evidence, which more pretraining does not close.
- Figures are generated at runtime by the notebook, not committed.

---

## 11. Recommended next steps (in order)

1. **Get negative evidence.** Cut Sentinel-1 tiles at the same locations on dates with no reported spill and run the trained models on them. Count false alarms per tile. This cannot be done from the cloud session used so far (no access to the Sentinel-1 archive, no credentials) and needs the NGA-Spill preprocessing to be matched (calibration, speckle filtering, terrain correction, clipping, projection, tiling), which is undocumented (limitation 1). Order of work: get the preprocessing description from the curator, then download from the Copernicus Data Space or ASF (free account), process, run. Meanwhile `rescore.py` gives a weak proxy on near-empty tiles (§8d), and the authors may already hold oil-free patches.
2. **Contact the data curator** (Lukumon Lateef; ORCID 0000-0003-2383-5820, per the record). Not sent yet (no way to email at the moment); the questions are kept here so they can be sent later: how were masks made, how were images calibrated/cropped, band order, is the code repository available, are there oil-free patches. Also mention the work, since the dataset is CC BY and the team may want to collaborate or review.
3. **Audit labels.** Start with the 21 pairs carrying two or more flags in `results/label_audit_candidates.csv`, then the rest of the flagged list; check against NOSDRA reports or optical imagery. This needs a person looking at images, so it is not done yet. Decide whether to relabel or drop.
4. **Multi-seed** the final configuration (SegFormer, fusion) to put error bars on the headline.
5. **Detection-level metric**: fraction of slicks (connected components) found, and false components per tile.
6. Only then consider SAR/marine pretraining.

---

## 12. Experiment register

| Version | Date | What | Status |
|---|---|---|---|
| Smoke test | 2026-12-02 | tiny run, check pipeline on GPU | done |
| Baseline | 2026-12-02/03 | 3 models × 5 folds (vv3) | done, 7.1 |
| A | 2026-12-03 | hold-outs bay and time, 3 models | done, 7.2 |
| B | 2026-12-03/04 | SegFormer: cap50, vvvh, scratch × 5 folds | done, 7.3 |

Code for each run is tagged in git (`kaggle-baseline`, `kaggle-A-holdouts`, `kaggle-B-ablations`; see README). From the next run, `done.json` also stores a fingerprint of `nga_train.py` and the library versions.

Raw Kaggle logs: `results/raw_logs/`. Files pulled from Kaggle: `results/pulled/`. Tidy tables: `results/*.csv`, rebuilt by `pull_results.py` (or by the notebook).

### Reproduce
```
uv run --with kaggle --with pandas python pull_results.py <owner>/<notebook-slug>   # fetch new results
uv run --with jupyter --with pandas --with matplotlib --with numpy jupyter lab      # open analysis_notebook.ipynb
python make_folds.py ; python prep_cache.py            # once, locally
# Kaggle: kaggle_runbook.ipynb (training), then analysis_notebook.ipynb (tables and charts)
python nga_train.py all --exps fold0,fold1,fold2,fold3,fold4   # baseline, all 3 models
```
Library versions matter because Kaggle updates its software image over time, so the same code can behave slightly differently later. The runs above did not record them (unknown, cannot be recovered). From the next run on, `nga_train.py` prints them and saves them in each run's `done.json` (`env`: Python, torch, CUDA, GPU, segmentation_models_pytorch, transformers, timm, numpy, pandas). Nothing needs pasting by hand.


---

## 13. Chart guide: what each chart shows and how to judge it

The notebook draws these. "Good / worrying" rows are my rules of thumb for this project, not published benchmarks. Judge changes against the fold-to-fold spread (SD ≈ 0.013–0.018 pooled IoU): a difference smaller than that is noise.

### Results charts (need only the tables)

**01 Dataset overview** (4 panels). *Map*: where tiles are; dot size = number of dates; the box marks Bayelsa. *Oil share per tile*: histogram on a log axis with 30% and 50% lines. *Tiles vs oil pixels*: for each oil-share band, the share of tiles and the share of all oil pixels. *Pairs per month*: when images were taken.
Reads as: most tiles hold little oil, but the few mostly-oil tiles carry a large slice of the oil pixels (tiles above 30% oil are about 6% of tiles but 36.5% of oil pixels), and Nov–Dec 2016 holds 34% of all pairs. Worrying if: one place or month dominates (the time hold-out then says little).

**02 Experiment splits.** One bar per experiment: train, validation, test, and unused buffer counts. Shows that the buffer is a real cost (tiles thrown away to prevent leakage) and that sizes differ by fold (test 210–212 per fold, 116 Bayelsa, 134 Dec 2016). Good: test sets of similar size; train much larger than validation.

**03 Model comparison.** Three panels (pooled IoU, per-tile IoU, IoU on ≤30% tiles). Each dot is one test fold, the bar is the mean, and the number is the mean. Good: a model whose dots sit higher *and* tighter. Worrying: wide vertical spread (the model is unstable across places), or a ranking that flips between panels (it depends on the measure). Here SegFormer is best pooled, fusion best on the other two.

**04 Large-tile check.** For each experiment: black dot = pooled IoU, hollow dot = pooled IoU without mostly-oil tiles, grey square = per-tile mean; the number is the gap. Good: small gap (0.02–0.04, as here), meaning the big tiles lift the score only a little. Worrying: a gap above ~0.08, or the grey square far below the others (the model is good on big oil areas and weak on small slicks; here per-tile ≈ 0.75 versus pooled ≈ 0.85 shows this partly).

**05 Fusion margin.** Weighted fusion minus the best single model, per experiment and measure. Above zero = fusion helps. Good: mostly positive bars. Here: ≤30% better in 7/7, per tile in 6/7, pooled in 5/7, and gains are small (a few thousandths), so fusion is a robustness gain, not a big one.

**06 Generalisation.** Five-fold mean (line = range over folds) next to the Bayelsa-box and Dec-2016 hold-outs, pooled and ≤30%. Good: hold-out dots inside or near the CV range. Worrying: a hold-out far below the CV range. Here they match, except U-Net on Bayelsa (0.764 vs 0.823 mean), which shows one model failing on a new area while the others do not.

**07 Training curves.** Validation IoU per epoch for each model and experiment; the circle marks the saved best epoch. Good: a rise that flattens, circle near the end, models close together. Worrying: strong zig-zag (unstable training; fold 3 is the worst here), circle very early followed by decline (overfitting), or a curve still rising at epoch 25 (needs more epochs).

**08 Precision vs recall.** Each dot is one model on one test set; the dashed diagonal means precision = recall. Above the line: it misses oil more than it over-calls (cautious); below: it over-calls. Good: dots in the top-right, close to the line. Here all sit between 0.81 and 0.96 on both, most above 0.88; the fused model is near the diagonal on every set, with the Dec-2016 set the most cautious (precision 0.95, recall 0.90). Note this only counts pixels inside images that contain oil, so it says nothing about false alarms on oil-free scenes (limitation 2).

**09 Ablations.** SegFormer under four settings, each dot a test fold. Good: dots overlapping the baseline means "no effect". Only "no ImageNet weights" is clearly lower. A real improvement would need the whole cloud above the baseline cloud, in most folds.

### Prediction charts (need the saved predictions, see §14)

**P1 Gallery.** Worst, median and best tiles (among tiles with ≥0.5% oil). Columns: radar image, label outline (orange), prediction outline (aqua), error map: grey = correct, orange = false alarm, blue = missed oil. This is the chart for *looking*: do the "worst" tiles fail because the model is wrong, or because the label is (unlabelled slick, label covering plain dark water)? If the worst cases are mostly label problems, the real accuracy is higher than the IoU says.

**P2 IoU vs oil share.** One dot per test tile. Good: a flat cloud near the top. Expected: low IoU for tiny slicks (left side), higher for large ones. A cluster of near-zero dots on tiles with substantial oil means total misses and deserves a gallery look.

**P3 Threshold sweep.** Pooled IoU as the probability cut-off moves from 0 to 1. Good: a wide flat top around the chosen threshold (dashed line), meaning the result does not hinge on the exact cut-off. Worrying: a sharp peak, or the dashed line far from the peak (threshold picked on validation does not transfer).

**P4 IoU by spill size.** Pooled IoU for tiles grouped by oil share, with tile counts. Shows where the score comes from. Expected: lowest for ≤1%. Worrying: bars with tiny counts (n < 10) read as noise.

### Quick reference
| Measure | Looks good | Treat with caution |
|---|---|---|
| Pooled IoU (here 0.85) | above ~0.80 *and* close to ≤30% score | far above per-tile IoU (big tiles carry it) |
| IoU per tile (here 0.75) | within ~0.10 of pooled | much lower: small slicks missed |
| Precision and recall | both ≥ 0.9, within ~0.05 of each other | one high, one low: set threshold or class balance |
| Fold spread (SD) | ≤ 0.02 | > 0.03: unstable across places |
| Fusion vs best single | positive in most experiments | negative in most: not worth the extra cost |

---

## 14. Getting the prediction charts

The prediction charts need two things that the normal pull does not fetch.

1. **Saved predictions from Kaggle.** Every run already writes `test_probs.npy` and `test_idx.npy` into `runs/<exp>_<model>_<input>/`. Fetch them with
   `uv run --with kaggle --with pandas python pull_results.py <owner>/<slug> --version N --predictions`.
   They are stored in `results/pulled_heavy/` (about 30–60 MB per model, not in git). Choose a notebook version that has all three models for the experiment you want: Version A holds `bay` and `time` for the three models. The baseline five folds live in the earlier session's version. Version B has SegFormer only, and its settings are named `cap50`, `vvvh`, `scratch`, so it gives no fused `vv3` charts.
2. **The data cache** made by `prep_cache.py` (`nga_images.npy`, `nga_masks.npy`, `nga_meta.csv`, `nga_stats.json`). It stays on your machine; set `CACHE_DIR` in the last notebook cell if it is not found automatically.

Then run the last notebook cell: it draws P1–P4 for every experiment found. It was tested on synthetic data only; on real data please look at P1 first.
