"""Build a compact cache of NGA-Spill so the Kaggle upload is ~1.4 GB instead of ~4.5 GB.

Run locally (nothing to install globally):
  uv run --with rasterio --with numpy --with pandas --with matplotlib python prep_cache.py \
      --root path/to/folder/that/contains/NGA-Spill --folds nga_folds.csv --out cache --quicklook

Outputs in --out:
  nga_images.npy  float16 (N, 2, 515, 515)   band 1 = VV, band 2 = VH, dB (nodata filled with tile median)
  nga_masks.npy   uint8   (N, 515, 515)      0 = no oil, 1 = oil, 255 = invalid / padding (ignored in loss + metrics)
  nga_meta.csv    nga_folds.csv + valid_frac + use   (row order == array order)
  nga_stats.json  clip ranges (0.5 / 99.5 percentiles) for VV, VH, VV-VH
  ql_*.png        contact sheets for eyeballing label quality (with --quicklook)
"""
import argparse, json, os
from pathlib import Path
import numpy as np, pandas as pd, rasterio

S = 515
ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True)
ap.add_argument("--folds", default="nga_folds.csv")
ap.add_argument("--out", default="cache")
ap.add_argument("--min_valid", type=float, default=0.5, help="drop tiles with less valid-pixel fraction than this")
ap.add_argument("--quicklook", action="store_true")
a = ap.parse_args()

root, out = Path(a.root), Path(a.out)
out.mkdir(parents=True, exist_ok=True)
df = pd.read_csv(a.folds)

def resolve(rel):
    p = Path(rel)
    for c in (root / p, root / Path(*p.parts[1:]), root.parent / p):
        if c.exists():
            return c
    raise FileNotFoundError(f"{rel} not found under {root}")

N = len(df)
imgs = np.lib.format.open_memmap(out / "nga_images.npy", mode="w+", dtype=np.float16, shape=(N, 2, S, S))
msks = np.lib.format.open_memmap(out / "nga_masks.npy", mode="w+", dtype=np.uint8, shape=(N, S, S))
valid_frac = np.zeros(N, dtype=np.float32)
pool = {"vv": [], "vh": [], "dr": []}
rng = np.random.default_rng(0)

for i, r in enumerate(df.itertuples()):
    ip = resolve(r.path)
    mp = ip.parent.parent / "masks" / ip.name
    with rasterio.open(ip) as s:
        x = s.read().astype(np.float32)
    with rasterio.open(mp) as s:
        m = s.read(1)
    h, w = x.shape[1:]
    X = np.full((2, S, S), np.nan, np.float32); X[:, :h, :w] = x[:, :S, :S]       # pad (one tile is 515x514)
    M = np.full((S, S), 255, np.uint8)
    M[:min(h, S), :min(w, S)] = m[:S, :S].astype(np.uint8)
    ok = np.isfinite(X).all(0) & (M != 255)
    valid_frac[i] = ok.mean()
    M[~ok] = 255
    fill = float(np.median(X[:, ok], axis=1).mean()) if ok.any() else -20.0
    X[:, ~ok] = fill
    imgs[i] = X.astype(np.float16)
    msks[i] = M
    if ok.any():
        v = X[:, ok][:, ::7]
        pool["vv"].append(v[0]); pool["vh"].append(v[1]); pool["dr"].append(v[0] - v[1])
    if i % 100 == 0:
        print(f"{i}/{N}", flush=True)

imgs.flush(); msks.flush()
stats = {}
for k, v in pool.items():
    v = np.concatenate(v)
    lo, hi = np.percentile(v, [0.5, 99.5])
    stats[k] = {"lo": float(lo), "hi": float(hi), "mean": float(v.mean()), "std": float(v.std())}
(out / "nga_stats.json").write_text(json.dumps(stats, indent=2))

df["valid_frac"] = valid_frac
df["use"] = valid_frac >= a.min_valid
df.to_csv(out / "nga_meta.csv", index=False)
print("clip ranges (dB):", {k: (round(v['lo'], 1), round(v['hi'], 1)) for k, v in stats.items()})
print("tiles dropped (valid < %.0f%%):" % (100 * a.min_valid), int((~df.use).sum()),
      df.loc[~df.use, "id"].tolist())
print("tiles with some invalid pixels:", int((valid_frac < 0.999).sum()))
print("sizes (GB):", {f: round(os.path.getsize(out / f) / 1e9, 2) for f in ("nga_images.npy", "nga_masks.npy")})

if a.quicklook:
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = df[df.use]
    sets = {"ql_high_oil": d.sort_values("oil_frac", ascending=False).index[:12],
            "ql_tiny_oil": d.sort_values("oil_frac").index[:12],
            "ql_random": rng.choice(d.index, 12, replace=False)}
    lo, hi = stats["vv"]["lo"], stats["vv"]["hi"]
    for name, idx in sets.items():
        fig, ax = plt.subplots(3, 4, figsize=(16, 12))
        for a_, j in zip(ax.ravel(), idx):
            v = np.clip((imgs[j, 0].astype(np.float32) - lo) / (hi - lo), 0, 1)
            a_.imshow(v, cmap="gray"); a_.contour(msks[j] == 1, levels=[0.5], colors="red", linewidths=0.8)
            a_.set_title(f"{df.id[j]}  oil {100 * df.oil_frac[j]:.2f}%", fontsize=9); a_.axis("off")
        fig.tight_layout(); fig.savefig(out / f"{name}.png", dpi=80); plt.close(fig)
    print("wrote quick-look sheets:", list(sets))
