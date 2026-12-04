# Oil-Spill Segmentation Experiments: Version 1 vs Version 2

## 1. Overview

This document compares two experiment versions for oil-spill
segmentation using Sentinel-1-derived inputs and deep-learning models.

-   **Version 1** evaluates two separate holdout experiments: a
    geographic holdout (`bay`) and a temporal holdout (`time`).
-   **Version 2** evaluates three input/training configurations using
    five-fold cross-validation: `vv3_cap50`, `vvvh`, and `vv3_scratch`.

The results are useful for understanding model performance,
input-channel choices, and generalisation. However, the two versions use
different evaluation protocols and should **not be compared as if they
were evaluated on the same test data**.

## 2. Terminology

  -----------------------------------------------------------------------
  Label                               Meaning
  ----------------------------------- -----------------------------------
  `vv3`                               The VV radar channel is repeated
                                      three times: `[VV, VV, VV]`. This
                                      creates a three-channel input for
                                      architectures or pretrained
                                      encoders that expect three
                                      channels. It does not add new radar
                                      information.

  `vvvh`                              Three input channels are used:
                                      `[VV, VH, VV−VH]`. This gives the
                                      model VV, VH, and their difference.

  `scratch`                           The model is trained from randomly
                                      initialised weights rather than
                                      starting from pretrained weights.

  `cap50`                             An experiment label used in Version
                                      2. The available log summary does
                                      not establish exactly what quantity
                                      is capped, so the label should not
                                      be interpreted more specifically
                                      without checking the experiment
                                      configuration.

  `IoU`                               Intersection over Union: the
                                      overlap between predicted oil
                                      pixels and ground-truth oil pixels.

  `F1`                                Harmonic mean of precision and
                                      recall.

  `Precision`                         Of all pixels predicted as oil, the
                                      proportion that are actually oil.

  `Recall`                            Of all ground-truth oil pixels, the
                                      proportion correctly predicted as
                                      oil.

  `IoU/tile`                          Mean IoU calculated per tile,
                                      rather than pooling all pixels
                                      across the test set.

  `IoU ≤30%`                          Pooled IoU on test tiles whose oil
                                      fraction is at most 30%.
  -----------------------------------------------------------------------

## 3. Version 1: Holdout experiments

Version 1 contains two separate holdout evaluations. Both use `vv3`
inputs and evaluate U-Net, DeepLabV3+, and SegFormer, followed by
probability-fusion experiments.

### 3.1 Bay holdout

  ---------------------------------------------------------------------------------------
  Metric           U-Net   DeepLabV3+   SegFormer    Average   Weighted        Weighted +
                                                      fusion     fusion   post-processing
  ----------- ---------- ------------ ----------- ---------- ---------- -----------------
  IoU             0.7638       0.8260      0.8519     0.8481     0.8497            0.8497

  F1              0.8661       0.9047      0.9200     0.9178     0.9187            0.9187

  Precision       0.9258       0.9112      0.9037     0.9258     0.9259            0.9265

  Recall          0.8137       0.8983      0.9369     0.9100     0.9116            0.9110

  IoU/tile        0.6908       0.6492      0.7164     0.7037     0.7119            0.7076

  IoU ≤30%        0.8087       0.7879      0.8040     0.8175     0.8192            0.8192
  ---------------------------------------------------------------------------------------

**Split sizes:** 677 training tiles, 180 validation tiles, and 116 test
tiles.

**Selected weighted-fusion settings:** - Model weights: U-Net 0.4,
DeepLabV3+ 0.2, SegFormer 0.4. - Post-processing: morphological opening
disabled; minimum connected-component area 150 pixels. - Weighted +
post-processing IoU 95% bootstrap interval: **0.8241--0.8673**.

**Interpretation:** SegFormer had the highest single-model pooled IoU.
Weighted fusion was slightly below SegFormer on pooled IoU (0.8497 vs
0.8519), although fusion improved precision and the low-oil-tile IoU.
Post-processing did not improve the reported pooled IoU over weighted
fusion.

### 3.2 Time holdout

  ---------------------------------------------------------------------------------------
  Metric           U-Net   DeepLabV3+   SegFormer    Average   Weighted        Weighted +
                                                      fusion     fusion   post-processing
  ----------- ---------- ------------ ----------- ---------- ---------- -----------------
  IoU             0.8559       0.8386      0.8509     0.8574     0.8585            0.8585

  F1              0.9223       0.9122      0.9194     0.9232     0.9239            0.9239

  Precision       0.9410       0.9635      0.9429     0.9551     0.9534            0.9535

  Recall          0.9044       0.8661      0.8971     0.8935     0.8961            0.8960

  IoU/tile        0.7427       0.7219      0.7511     0.7556     0.7589            0.7588

  IoU ≤30%        0.8103       0.7957      0.8120     0.8198     0.8210            0.8211
  ---------------------------------------------------------------------------------------

**Split sizes:** 560 training tiles, 140 validation tiles, and 134 test
tiles.

**Selected weighted-fusion settings:** - Model weights: U-Net 0.3,
DeepLabV3+ 0.3, SegFormer 0.4. - Post-processing: morphological opening
disabled; minimum connected-component area 50 pixels. - Weighted +
post-processing IoU 95% bootstrap interval: **0.8248--0.8756**.

**Interpretation:** Weighted fusion achieved the best pooled IoU in this
holdout, at 0.8585. This is a small improvement over the best single
model, U-Net at 0.8559. Fusion also had the highest reported per-tile
IoU and low-oil-tile IoU.

## 4. Version 2: Five-fold cross-validation

Version 2 evaluates three configurations across five folds.

  ----------------------------------------------------------------------------------
  Configuration          IoU         F1   Precision     Recall   IoU/tile   IoU ≤30%
  --------------- ---------- ---------- ----------- ---------- ---------- ----------
  `vv3_cap50`       0.8516 ±   0.9198 ±    0.9185 ±   0.9216 ±   0.7477 ±   0.8209 ±
                       0.015      0.008       0.020      0.013      0.011      0.009

  `vvvh`          **0.8558 ± **0.9222 ±  **0.9213 ± **0.9233 ±   0.7471 ± **0.8227 ±
                     0.013**    0.007**     0.015**    0.006**      0.016    0.011**

  `vv3_scratch`     0.8104 ±   0.8952 ±    0.8978 ±   0.8941 ±   0.6924 ±   0.7780 ±
                       0.018      0.011       0.023      0.032      0.024      0.015
  ----------------------------------------------------------------------------------

Values are reported as mean ± standard deviation across the five folds.

### 4.1 What Version 2 indicates

-   `vvvh` achieved the highest mean pooled IoU: **0.8558**, compared
    with **0.8516** for `vv3_cap50`.
-   The absolute IoU difference is **0.0042**.
-   `vvvh` also had higher mean F1, precision, recall, and low-oil-tile
    IoU.
-   `vv3_cap50` had a marginally higher mean IoU/tile: 0.7477 vs 0.7471.
-   `vv3_scratch` performed substantially worse than the other two
    configurations in this experiment.

The `vvvh` improvement over `vv3_cap50` is modest. The reported
fold-to-fold standard deviations do not, by themselves, establish that
the difference is statistically significant.

## 5. Direct comparison: what can and cannot be concluded

### 5.1 What the results support

1.  **The VV/VH-derived input is promising.** In Version 2, `vvvh`
    outperformed `vv3_cap50` on pooled IoU and most other reported
    metrics.
2.  **Pretraining appears important in this experiment.** The
    `vv3_scratch` configuration scored lower than `vv3_cap50`. This
    comparison is between the configurations as run; it should not be
    generalised beyond the tested setup.
3.  **Fusion is not consistently beneficial.** In Version 1, fusion
    helped the time holdout slightly, but did not beat SegFormer on
    pooled IoU in the bay holdout.
4.  **Evaluation at both pooled-pixel and per-tile levels matters.** The
    ranking can change depending on whether pixels are pooled across the
    dataset or each tile receives equal weight.

### 5.2 Why Version 1 and Version 2 are not directly comparable

Version 1 reports results from two individual holdout splits: one
geographic (`bay`) and one temporal (`time`). Version 2 reports averages
and standard deviations across five folds, using different experiment
configurations.

Therefore, comparing Version 1's best holdout IoU of 0.8585 directly
against Version 2's `vvvh` mean IoU of 0.8558 does **not** establish
that Version 1 is better. The test samples, split strategy, and
aggregation differ.

## 6. Practical conclusion

Based on the available results:

-   Use **Version 2's five-fold cross-validation** as the stronger
    primary estimate of performance across folds.
-   Keep the **geographic and temporal holdouts from Version 1** as
    separate generalisation checks. They answer different questions from
    ordinary cross-validation.
-   Continue investigating **`vvvh`** because it produced the best
    Version 2 mean pooled IoU.
-   Do not assume that an ensemble is automatically better. The Version
    1 results show that its benefit depends on the holdout.
-   Before making a final claim about the best model, verify that the
    same model-selection, threshold-selection, and test-evaluation
    procedures are applied consistently and that the fold-level results
    support the summary.

## 7. Important interpretation notes

-   A higher pooled IoU does not necessarily mean better performance on
    every tile. `IoU/tile` answers a different question by weighting
    tiles equally.
-   Precision and recall describe different error tendencies. Higher
    precision means fewer false-positive oil predictions; higher recall
    means fewer missed oil pixels.
-   The confidence intervals shown for Version 1's weighted +
    post-processing results are bootstrap intervals for those holdout
    test predictions. The Version 2 ± values are standard deviations
    across folds. They are different uncertainty summaries and should
    not be treated as interchangeable.
-   The available Version 2 summary shows the configuration-level
    results above. It does not, on its own, establish a fair
    three-architecture ensemble comparison.
-   The exact meaning of `cap50` should be confirmed from the experiment
    configuration or training code before it is described more
    specifically.

------------------------------------------------------------------------

**Overall:** Version 2 provides the more informative cross-fold
comparison, and `vvvh` is the strongest configuration in that set.
Version 1 adds valuable geographic and temporal holdout evidence, with
fusion helping modestly on the temporal holdout but not on the bay
holdout. The two versions complement each other; they should not be
ranked against one another as if they used identical test sets.
