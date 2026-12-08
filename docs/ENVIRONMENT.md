# Environment recording

Library versions change results slightly and can break code, and Kaggle updates its software image over time. This file describes how the environment of a run is captured. The runs reported so far (baseline, A, B) predate it, so their versions are unknown.

## What is captured

1. **Notebook output.** The setup cell of `kaggle_runbook.ipynb` prints Python, GPU and driver (`nvidia-smi`) and the installed packages (`pip list`).
2. **`done.json` of every run** (written by `nga_train.py`) contains:
   - `env`: Python, torch, CUDA, GPU name, segmentation_models_pytorch, transformers, timm, numpy, pandas;
   - `env.nga_train_blob_sha1`: the git blob hash of the exact `nga_train.py` that ran. Find the commit with `git log --all --find-object=<hash> -- nga_train.py`.

## Reading it back

```bash
python3 -c "import json,glob;f=sorted(glob.glob('results/pulled/*/*/done.json'))[-1];print(f);print(json.load(open(f)).get('env'))"
```

## Pinning

`kaggle_runbook.ipynb` installs `segmentation-models-pytorch` unpinned. To fix it, change the first line to `!pip install -q "segmentation-models-pytorch==<version>"`. Kaggle's preinstalled packages (torch, transformers) cannot be pinned from the notebook; keep the printed `pip list` with the results.

## Recorded values

| Item | Value |
|---|---|
| Baseline, A, B (Kaggle) | not recorded |
| CPU smoke test | torch 2.15.0, smp 0.6.0, transformers 5.25.1, timm 1.0.31, huggingface-hub 2.5.0, Python 3.13 |
