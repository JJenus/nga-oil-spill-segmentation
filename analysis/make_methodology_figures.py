"""Figures for the methodology chapter: study area, sample tiles with ground truth, preprocessing, data splits.

  python analysis/make_methodology_figures.py --folds nga_folds.csv --cache cache --out figures/methodology

Needs nga_folds.csv (tile table) for the maps, and the cache made by prep_cache.py (nga_images.npy, nga_masks.npy,
nga_meta.csv, nga_stats.json) for the tile and preprocessing figures. Without --cache only the maps are drawn.
"""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

INK, SUB, GRID = "#191919", "#666666", "#e7e7e7"
BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#9c9c9c"
BOX = dict(lat=(4.2, 5.4), lon=(5.3, 6.7))          # Bayelsa hold-out box used in the study
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": SUB, "xtick.color": SUB,
                     "ytick.color": SUB, "axes.edgecolor": "#c2c2c2", "figure.facecolor": "white",
                     "axes.facecolor": "white", "savefig.facecolor": "white"})


def clean(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def add_box(ax, label=True):
    ax.add_patch(Rectangle((BOX["lon"][0], BOX["lat"][0]), BOX["lon"][1] - BOX["lon"][0],
                           BOX["lat"][1] - BOX["lat"][0], fill=False, ec=ORANGE, lw=1.6))
    if label:
        ax.text(BOX["lon"][0], BOX["lat"][1] + 0.05, "Bayelsa hold-out box", color=ORANGE, fontsize=9, va="bottom")


def fig_study_area(df, out):
    loc = df.groupby("tile").agg(lat=("lat", "first"), lon=("lon", "first"), n=("date", "nunique"))
    fig, ax = plt.subplots(1, 2, figsize=(12, 5), gridspec_kw={"width_ratios": [1.5, 1]})
    a = ax[0]
    a.scatter(loc.lon, loc.lat, s=8 + 10 * loc.n, c=BLUE, alpha=0.55, lw=0)
    add_box(a)
    a.set_xlabel("Longitude (°E)"); a.set_ylabel("Latitude (°N)"); a.set_aspect(1 / np.cos(np.radians(5)))
    a.set_title("Tile locations (dot size = number of dates)", loc="left"); clean(a)
    b = ax[1]
    m = pd.to_datetime(df.date.str.replace("_", "-")).dt.to_period("M").astype(str).value_counts().sort_index()
    b.bar(range(len(m)), m.values, color=BLUE)
    b.set_xticks(range(len(m))); b.set_xticklabels(m.index, rotation=90, fontsize=7)
    b.set_ylabel("Image/mask pairs"); b.set_title("Acquisition months", loc="left"); clean(b)
    fig.tight_layout(); fig.savefig(out / "fig1_study_area.png", dpi=170); plt.close(fig)


def scaled(x, st):
    return np.clip((x.astype(np.float32) - st["lo"]) / (st["hi"] - st["lo"]), 0, 1)


def fig_samples(cache, out):
    imgs = np.load(cache / "nga_images.npy", mmap_mode="r"); msks = np.load(cache / "nga_masks.npy", mmap_mode="r")
    meta = pd.read_csv(cache / "nga_meta.csv"); st = json.loads((cache / "nga_stats.json").read_text())
    bands = [("Small slick (0.5-3% oil)", 0.005, 0.03), ("Moderate (5-20% oil)", 0.05, 0.20),
             ("Large oil share (>50%)", 0.50, 1.01), ("Almost no oil (<0.1%)", 0.0, 0.001)]
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(len(bands), 3, figsize=(10.5, 3.4 * len(bands)))
    for r, (name, lo, hi) in enumerate(bands):
        c = np.where((meta.oil_frac >= lo) & (meta.oil_frac < hi))[0]
        if not len(c):
            for k in range(3): ax[r, k].axis("off")
            continue
        i = int(rng.choice(c)); vv, vh, m = scaled(imgs[i, 0], st["vv"]), scaled(imgs[i, 1], st["vh"]), np.asarray(msks[i])
        ax[r, 0].imshow(vv, cmap="gray", vmin=0, vmax=1); ax[r, 1].imshow(vh, cmap="gray", vmin=0, vmax=1)
        ax[r, 2].imshow(vv, cmap="gray", vmin=0, vmax=1)
        ov = np.zeros(m.shape + (4,)); ov[m == 1] = (0.96, 0.45, 0.19, 0.55); ov[m == 255] = (0.2, 0.4, 0.9, 0.5)
        ax[r, 2].imshow(ov)
        ax[r, 0].set_ylabel(f"{name}\n{meta.id[i]}", fontsize=9)
        for k, t in enumerate(["VV (dB, scaled)", "VH (dB, scaled)", "VV with ground-truth mask (orange)"]):
            if r == 0: ax[r, k].set_title(t, fontsize=10)
            ax[r, k].set_xticks([]); ax[r, k].set_yticks([])
    fig.tight_layout(); fig.savefig(out / "fig2_sample_tiles_ground_truth.png", dpi=150); plt.close(fig)


def fig_preprocessing(cache, out):
    imgs = np.load(cache / "nga_images.npy", mmap_mode="r"); st = json.loads((cache / "nga_stats.json").read_text())
    rng = np.random.default_rng(0); sel = np.sort(rng.choice(len(imgs), min(40, len(imgs)), replace=False))
    sub = np.stack([imgs[i][:, ::4, ::4] for i in sel]).astype(np.float32)
    vv, vh = sub[:, 0].ravel(), sub[:, 1].ravel(); dr = vv - vh
    fig, ax = plt.subplots(2, 3, figsize=(12, 7))
    for a, (v, k, t) in zip(ax[0], [(vv, "vv", "VV (dB)"), (vh, "vh", "VH (dB)"), (dr, "dr", "VV - VH (dB)")]):
        a.hist(v, bins=120, color=BLUE, alpha=0.8)
        for q in ("lo", "hi"): a.axvline(st[k][q], color=ORANGE, lw=1.5)
        a.set_title(f"{t}: clip range {st[k]['lo']:.1f} to {st[k]['hi']:.1f}", loc="left", fontsize=10)
        a.set_xlabel("dB"); a.set_yticks([]); clean(a)
    i = int(sel[0]); raw = imgs[i, 0].astype(np.float32)
    ax[1, 0].imshow(raw, cmap="gray"); ax[1, 0].set_title(f"Raw VV, {raw.min():.0f} to {raw.max():.0f} dB", loc="left", fontsize=10)
    ax[1, 1].imshow(scaled(raw, st["vv"]), cmap="gray", vmin=0, vmax=1); ax[1, 1].set_title("VV clipped and scaled to 0-1 (model input)", loc="left", fontsize=10)
    rgb = np.dstack([scaled(imgs[i, 0], st["vv"]), scaled(imgs[i, 1], st["vh"]), scaled(imgs[i, 0].astype(np.float32) - imgs[i, 1], st["dr"])])
    ax[1, 2].imshow(rgb); ax[1, 2].set_title("vvvh mode as colour: R=VV, G=VH, B=VV-VH", loc="left", fontsize=10)
    for a in ax[1]: a.set_xticks([]); a.set_yticks([])
    fig.tight_layout(); fig.savefig(out / "fig3_preprocessing.png", dpi=150); plt.close(fig)


def fig_splits(df, out):
    fig, ax = plt.subplots(1, 2, figsize=(12, 5), gridspec_kw={"width_ratios": [1.3, 1]})
    a = ax[0]; cols = [BLUE, ORANGE, AQUA, "#7b61c4", "#c9a227"]
    for f in sorted(df.fold.unique()):
        d = df[df.fold == f].groupby("tile").first()
        a.scatter(d.lon, d.lat, s=14, color=cols[int(f) % 5], label=f"Fold {int(f)}", lw=0, alpha=0.8)
    add_box(a); a.legend(frameon=False, fontsize=8, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    a.set_xlabel("Longitude (°E)"); a.set_ylabel("Latitude (°N)"); a.set_aspect(1 / np.cos(np.radians(5)))
    a.set_title("Spatial folds (whole locations go to one fold)", loc="left"); clean(a)
    b = ax[1]; exps = [f"fold{k}" for k in range(5)] + ["bay", "time"]; roles = ["train", "val", "test", "buffer"]
    rc = {"train": BLUE, "val": ORANGE, "test": AQUA, "buffer": "#c2c2c2"}
    bottom = np.zeros(len(exps))
    for r in roles:
        v = np.array([(df[f"role_{e[4:] if e.startswith('fold') else e}"] == r).sum() if e.startswith("fold") or e == "bay" else (df.time_split == r).sum() for e in exps])
        b.bar(exps, v, bottom=bottom, color=rc[r], label=r, edgecolor="white", lw=0.8); bottom += v
    b.set_ylim(0, bottom.max() * 1.12); b.set_ylabel("Image/mask pairs"); b.legend(frameon=False, fontsize=8, ncol=4, loc="upper center"); b.set_title("Pairs per split (time: validation is taken from the train share)", loc="left", fontsize=9); clean(b)
    fig.tight_layout(); fig.savefig(out / "fig4_splits.png", dpi=170); plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--folds", default="nga_folds.csv"); p.add_argument("--cache", default=None); p.add_argument("--out", default="figures/methodology")
    a = p.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(a.folds)
    fig_study_area(df, out); fig_splits(df, out)
    if a.cache:
        c = Path(a.cache); fig_samples(c, out); fig_preprocessing(c, out)
    print("saved to", out)
