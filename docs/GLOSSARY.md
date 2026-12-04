# Glossary

Plain-language meanings of every term in this project, grouped by topic.

## Radar data
- **SAR (synthetic aperture radar)**: a satellite radar that makes images by sending microwaves and recording the echo. Works at night and through cloud.
- **Sentinel-1**: the European (Copernicus) radar satellites that provide the images. Free.
- **GRD**: "ground range detected", the common ready-to-use Sentinel-1 product.
- **Backscatter**: how much radar signal returns to the satellite. Rough surfaces return a lot (bright); smooth surfaces return little (dark).
- **VV / VH**: polarisation. The signal is sent and received vertically (VV), or sent vertical and received horizontal (VH). They respond differently to the surface.
- **dB (decibel)**: a log scale for backscatter. Typical sea values are negative numbers (−5 to −30). Lower = darker.
- **Why oil looks dark**: oil dampens small waves, making the sea smoother, so less signal returns. Wind-calm water, algae and river plumes can do the same, which is the root of false alarms.
- **Speckle**: grainy noise inherent to radar images.
- **Look-alike**: a dark patch that is not oil (calm water, algae, rain cell, ship wake). The dataset has none labelled.
- **Pixel / 10 m**: one image dot covers 10 m × 10 m on the ground.
- **EPSG:32632**: the map projection (UTM zone 32N) the tiles use.
- **GeoTIFF**: an image file that also stores map location.

## Data
- **NGA-Spill**: the 1058-pair Niger Delta dataset we use (Zenodo, DOI 10.5281/zenodo.20111599, CC BY 4.0).
- **Zenodo / DOI**: a free research-data archive and the permanent identifier it gives each record, used for citing.
- **CC BY 4.0**: licence allowing any use, including adapting, provided the creators are credited.
- **Tile**: one 515 × 515 image (about 5 km square).
- **Mask / label**: an image of the same size where each pixel says oil (1) or not (0).
- **Pair**: an image with its mask.
- **Tile location / date**: where the tile is and when it was taken. The same location can appear on many dates.
- **Valid / invalid pixels**: pixels with real data vs missing (nodata).
- **Clip, normalise**: limiting values to a range and rescaling, so every image has similar numeric scale.
- **Cache**: our compact pre-processed copy of the data.
- **Oil fraction**: share of a tile's pixels that are oil.
- **Unlabelled slick**: a real slick missing from the mask.

## Models
- **Segmentation**: deciding for every pixel what it is (here oil or not).
- **Encoder / decoder**: the encoder shrinks the image into features; the decoder turns them back into a pixel map.
- **Backbone**: the encoder part (ResNet-34 or MiT-B1).
- **U-Net**: a model with skip connections from encoder to decoder, good at fine outlines.
- **DeepLabV3+**: a model that looks at several scales at once (atrous/dilated convolutions).
- **SegFormer**: a transformer-based model (self-attention), efficient and strong at global context.
- **ResNet-34 / MiT-B1**: the specific encoder networks used.
- **Parameters**: the numbers the model learns; more = bigger model.
- **ImageNet**: a large photo collection used to pre-train models.
- **Pre-training / transfer learning**: starting from weights learnt on another task instead of random numbers.
- **From scratch**: starting from random weights (our "No ImageNet" test).
- **Head**: the final layers that produce the oil probability; always newly initialised.
- **Probability map**: per-pixel chance of oil (0 to 1).
- **Threshold**: probability above which a pixel is called oil (we tune it on validation, default 0.5).
- **Fusion / ensemble**: combining several models' outputs. **Average** = equal weights; **weighted** = weights chosen on validation.
- **TTA (test-time augmentation)**: predicting on a flipped copy too and averaging. Costs time, steadier output.
- **Post-processing**: cleaning the mask after prediction. **Opening** removes thin specks; **min area** deletes blobs smaller than N pixels.

## Training
- **Epoch**: one pass through the training data.
- **Early stopping / patience**: stop when validation has not improved for N (8) epochs.
- **Batch size**: images processed together.
- **Crop**: a random square cut out of a tile for training.
- **Loss**: the score the model tries to lower while training.
- **BCE (binary cross-entropy)**: penalises wrong per-pixel probabilities.
- **Dice loss**: penalises poor overlap; helps when oil is rare.
- **Masked loss**: ignores invalid pixels.
- **Class imbalance**: far more non-oil than oil pixels. We handle it with forced-oil crops and Dice.
- **pos_weight**: a BCE option to up-weight oil pixels. Not used.
- **Sampler weight 1/√count**: tiles from frequently repeated locations are drawn less often.
- **Optimiser / AdamW**: the algorithm that updates parameters. **Learning rate (lr)**: step size. **Weight decay**: a small penalty keeping weights small.
- **Warm-up / cosine schedule**: lr rises gently then falls smoothly.
- **Frozen encoder**: encoder not updated for the first epochs.
- **Mixed precision (fp16)**: faster maths with half-size numbers.
- **Augmentation**: random changes (flips, rotations, brightness, speckle) that stand in for more data.
- **Seed**: starting value of the random generator. Different seeds give slightly different results.
- **Overfitting**: memorising training data and failing on new data.

## Metrics
- **TP / FP / FN**: true positive (oil found), false positive (false alarm), false negative (oil missed).
- **IoU (intersection over union)**: overlap ÷ combined area of predicted and true oil. 1 = perfect.
- **F1 / Dice**: another overlap score; at pixel level F1 and Dice are the same number. Always higher than IoU.
- **Precision**: of what we called oil, how much really was. High = few false alarms.
- **Recall**: of the real oil, how much we found. High = little missed.
- **Pooled IoU**: all pixels of all test tiles counted together. Big tiles dominate.
- **IoU per tile**: IoU of each tile, then averaged. Treats every tile equally.
- **IoU ≤30%**: pooled IoU using only test tiles with at most 30% oil, so mostly-oil tiles cannot carry the score.
- **Bootstrap 95% CI**: a range from re-sampling test blocks 500 times; roughly "where the true score likely lies". Resamples spatial blocks, not tiles.
- **SD across folds**: how much the score moves between folds.
- **Mean ± SD**: average and spread.

## Evaluation design
- **Train / validation / test**: train = learn from; validation = tune choices; test = final unbiased score.
- **Cross-validation (5-fold)**: repeat the experiment 5 times with a different test group.
- **Spatial CV**: groups are places, so test places are unseen.
- **Leakage**: information from test data sneaking into training (for example neighbouring tiles), which inflates scores.
- **Spatial block**: a cluster of nearby tiles kept together.
- **Buffer**: unused tiles between train and test places (7.6 km).
- **Hold-out**: a test set separate from the folds. **Bay** = Bayelsa box; **time** = Dec 2016.
- **Ablation**: remove or change one ingredient to see how much it mattered.
- **Baseline**: the reference setting other results are compared with.
- **Noise level**: differences smaller than fold-to-fold variation cannot be trusted.
- **Detection-level metric**: scoring whole slicks (found or not) rather than pixels. Not yet done.
- **Negative tiles / false-positive rate**: tiles with no oil, used to count false alarms. Not yet available.

## Tools and places
- **Kaggle**: the free notebook service with GPUs that runs training.
- **Version / "Save & Run All"**: Kaggle's way of running a notebook top to bottom in a fresh session; `/kaggle/working` starts empty each version.
- **Notebook (.ipynb)**: a document of runnable cells.
- **Run book**: step-by-step instructions to reproduce the experiments.
- **Niger Delta / Bayelsa**: the study region and a state inside it.
- **NOSDRA**: Nigeria's oil-spill regulator, which publishes spill reports we could use for checking.
- **Trujillo / Peruvian datasets**: marine oil-spill datasets considered for extra pre-training (deferred).
- **Git / GitHub / commit**: version control for the code and notes.
