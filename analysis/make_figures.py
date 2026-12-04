"""Charts for the NGA oil spill study.

  python analysis/make_figures.py results                      # needs results/*.csv (from parse_logs.py) + nga_folds.csv
  python analysis/make_figures.py predictions --cache cache --runs runs --exp fold0
                                                                # needs the data cache + downloaded Kaggle runs folder

Palette: validated categorical slots 1-3 (blue, orange, aqua) for the three models; the fused result is drawn in
neutral ink. Orange and aqua sit below 3:1 contrast on white, so every series is also direct-labelled and the
numbers are in results/*.csv.
"""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

INK, SUB, GRID, BASE = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#9c9c9c"
COL = {"unet": BLUE, "dlv3p": ORANGE, "segformer": AQUA, "weighted": INK, "average": GREY}
NAME = {"unet": "U-Net", "dlv3p": "DeepLabV3+", "segformer": "SegFormer", "average": "Average",
        "weighted": "Weighted fusion", "weighted+post": "Fusion + post-processing"}
MET = {"iou": "Pooled IoU", "iou_img": "IoU per tile (mean)", "iou_le30": "Pooled IoU, tiles with ≤30% oil"}
FOLDS = [f"fold{k}" for k in range(5)]
EXPS = FOLDS + ["bay", "time"]
EXP_NAME = {**{f: f"Fold {f[-1]}" for f in FOLDS}, "bay": "Bayelsa box", "time": "Dec 2016"}
DPI = 170

plt.rcParams.update({"font.family": ["DejaVu Sans"], "font.size": 10, "text.color": INK, "axes.labelcolor": SUB,
                     "xtick.color": SUB, "ytick.color": SUB, "axes.edgecolor": BASE, "axes.linewidth": 0.8,
                     "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white"})


def style(ax, grid="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=3, width=0.8)
    if grid:
        ax.grid(axis=grid, color=GRID, lw=0.8); ax.set_axisbelow(True)


def title(fig, main, sub=None, y=0.995):
    fig.text(0.01, y, main, ha="left", va="top", fontsize=13, fontweight="bold", color=INK)
    if sub:
        fig.text(0.01, y - 0.045, sub, ha="left", va="top", fontsize=9.5, color=SUB)


def save(fig, out, name):
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / name, dpi=DPI, bbox_inches="tight"); plt.close(fig); print("wrote", out / name)


# ------------------------------------------------------------------ results mode
def fig_dataset(d, out):
    fig, ax = plt.subplots(2, 2, figsize=(12.5, 9.2))
    fig.subplots_adjust(top=0.86, hspace=0.38, wspace=0.22)
    title(fig, "NGA-Spill at a glance", f"{len(d)} image–mask pairs, {d.tile.nunique()} tile locations, {d.date.nunique()} acquisition dates (2015-05-28 to 2016-12-31)")
    # (a) map
    a = ax[0, 0]; t = d.groupby("tile").agg(lon=("lon", "first"), lat=("lat", "first"), n=("id", "size"))
    a.scatter(t.lon, t.lat, s=6 + 4 * t.n, color=GREY, alpha=0.75, lw=0)
    a.add_patch(Rectangle((5.3, 4.2), 1.4, 1.2, fill=False, ec=INK, lw=1.3))
    a.text(5.3, 5.46, "Bayelsa box (rough)", fontsize=9, color=INK)
    a.set_xlabel("Longitude (°E)"); a.set_ylabel("Latitude (°N)"); a.set_aspect(1 / np.cos(np.deg2rad(5)))
    a.set_title("Where the tiles are (dot size = number of dates)", loc="left", fontsize=10, color=INK); style(a, "both")
    # (b) oil fraction histogram
    a = ax[0, 1]; o = d.oil_frac.clip(lower=1e-5)
    a.hist(o, bins=np.logspace(-5, 0, 36), color=BLUE, ec="white", lw=0.6)
    a.set_xscale("log"); a.set_xlabel("Share of tile labelled oil (log scale)"); a.set_ylabel("Pairs")
    for v, lab in ((0.3, "30%"), (0.5, "50%")):
        a.axvline(v, color=INK, lw=1, ls=(0, (4, 3))); a.text(v * 1.08, a.get_ylim()[1] * 0.93, lab, fontsize=9, color=INK)
    a.set_title(f"Oil share per tile: median {d.oil_frac.median():.1%}, mean {d.oil_frac.mean():.1%}", loc="left", fontsize=10, color=INK); style(a)
    # (c) share of tiles vs share of oil pixels
    a = ax[1, 0]; edges = [0, .01, .10, .30, .50, 1.0001]; labs = ["≤1%", "1–10%", "10–30%", "30–50%", ">50%"]
    b = pd.cut(d.oil_frac, edges, labels=labs, include_lowest=True)
    sh_t = b.value_counts(normalize=True).reindex(labs).values
    px = d.oil_frac.groupby(b, observed=False).sum(); sh_p = (px / px.sum()).reindex(labs).values
    x = np.arange(len(labs)); w = 0.38
    a.bar(x - w / 2 - 0.02, sh_t * 100, w, color=BLUE, label="Share of tiles"); a.bar(x + w / 2 + 0.02, sh_p * 100, w, color=ORANGE, label="Share of all oil pixels")
    for xi, v in zip(x - w / 2 - 0.02, sh_t): a.text(xi, v * 100 + 0.8, f"{v:.0%}", ha="center", fontsize=8.5, color=INK)
    for xi, v in zip(x + w / 2 + 0.02, sh_p): a.text(xi, v * 100 + 0.8, f"{v:.0%}", ha="center", fontsize=8.5, color=INK)
    a.set_xticks(x); a.set_xticklabels(labs); a.set_xlabel("Oil share of the tile"); a.set_ylabel("%")
    a.legend(frameon=False, loc="upper right"); a.set_title("A few mostly-oil tiles hold a large share of the oil pixels", loc="left", fontsize=10, color=INK); style(a)
    # (d) pairs per month
    a = ax[1, 1]; m = pd.to_datetime(d.date, format="%Y_%m_%d").dt.to_period("M").value_counts().sort_index()
    xs = np.arange(len(m)); a.bar(xs, m.values, color=BLUE, width=0.7)
    a.set_xticks(xs[::2]); a.set_xticklabels([str(p) for p in m.index[::2]], rotation=45, ha="right", fontsize=8.5)
    for xi, v in zip(xs, m.values):
        if v >= 100: a.text(xi, v + 4, str(v), ha="center", fontsize=8.5, color=INK)
    a.set_ylabel("Pairs"); a.set_title("Nov–Dec 2016 holds 34% of all pairs", loc="left", fontsize=10, color=INK); style(a)
    save(fig, out, "01_dataset_overview.png")


def fig_design(runs, out):
    r = runs[runs.variant == "vv3"].groupby("exp").first().reindex(EXPS)
    used = 1057
    parts = pd.DataFrame({"Train": r.n_train, "Validation": r.n_val, "Test": r.n_test}); parts["Buffer (unused)"] = used - parts.sum(axis=1)
    cols = [BLUE, ORANGE, AQUA, "#d9d9d9"]
    fig, a = plt.subplots(figsize=(10.5, 4.6)); fig.subplots_adjust(top=0.80, left=0.12)
    title(fig, "How each experiment splits the data", "Counts of image–mask pairs; a ring of unused tiles keeps test and training tiles apart")
    left = np.zeros(len(EXPS))
    for c, col in zip(parts.columns, cols):
        a.barh(range(len(EXPS)), parts[c], left=left, color=col, ec="white", lw=1.5, height=0.62)
        for i, (l, v) in enumerate(zip(left, parts[c])):
            a.text(l + v / 2, i, f"{int(v)}", ha="center", va="center", fontsize=8.5, color="white" if col != "#d9d9d9" else INK)
        left += parts[c].values
    a.set_yticks(range(len(EXPS))); a.set_yticklabels([EXP_NAME[e] for e in EXPS]); a.invert_yaxis(); a.set_xlabel("Pairs (1057 usable; 1 of 1058 dropped for missing data)")
    a.legend(handles=[Patch(color=c, label=n) for n, c in zip(parts.columns, cols)], ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.12))
    style(a, "x"); save(fig, out, "02_experiment_splits.png")


def fig_models(fu, out):
    f = fu[(fu.variant == "vv3") & fu.exp.isin(FOLDS)]
    order = ["unet", "dlv3p", "segformer", "average", "weighted"]
    fig, ax = plt.subplots(1, 3, figsize=(13.5, 4.9)); fig.subplots_adjust(top=0.76, wspace=0.28)
    title(fig, "Model comparison across the five spatial folds", "Each dot is one test fold; the bar is the mean. Fusion is never worst and is best on the ≤30% measure")
    rng = np.random.default_rng(0)
    for a, (k, lab) in zip(ax, MET.items()):
        for i, m in enumerate(order):
            v = f[f.method == m].set_index("exp").reindex(FOLDS)[k].values
            a.scatter(i + rng.uniform(-0.12, 0.12, 5), v, s=26, color=COL[m], ec="white", lw=0.8, zorder=3)
            a.hlines(v.mean(), i - 0.3, i + 0.3, color=INK, lw=2, zorder=4)
            a.text(i, v.max() + (a.get_ylim()[1] - a.get_ylim()[0]) * 0.02, f"{v.mean():.3f}", ha="center", fontsize=8.5, color=INK)
        a.set_xticks(range(len(order))); a.set_xticklabels([NAME[m].replace(" fusion", "\nfusion").replace("DeepLabV3+", "DeepLab\nV3+") for m in order], fontsize=8.5)
        a.set_title(lab, loc="left", fontsize=10, color=INK); style(a)
    ax[0].set_ylabel("IoU")
    save(fig, out, "03_model_comparison.png")


def fig_gap(fu, out):
    w = fu[(fu.variant == "vv3") & (fu.method == "weighted")].set_index("exp").reindex(EXPS)
    fig, a = plt.subplots(figsize=(10.5, 5)); fig.subplots_adjust(top=0.80, left=0.14, right=0.88)
    title(fig, "Do the large-oil tiles carry the score?", "Weighted fusion. If they did, the pooled dot would sit far to the right of the ≤30% dot")
    y = np.arange(len(EXPS))
    for yi, e in zip(y, EXPS):
        r = w.loc[e]; a.plot([r.iou_le30, r.iou], [yi, yi], color=BASE, lw=2, zorder=1)
        a.text(r.iou + 0.006, yi, f"+{r.iou - r.iou_le30:.3f}", va="center", fontsize=8.5, color=SUB)
    a.scatter(w.iou, y, s=55, color=INK, zorder=3); a.scatter(w.iou_le30, y, s=55, facecolor="white", ec=INK, lw=1.6, zorder=3)
    a.scatter(w.iou_img, y, s=48, marker="s", color=GREY, zorder=3)
    a.set_yticks(y); a.set_yticklabels([EXP_NAME[e] for e in EXPS]); a.invert_yaxis(); a.set_xlabel("IoU"); a.set_xlim(0.68, 0.91)
    a.legend(handles=[Line2D([], [], marker="o", ls="", color=INK, label="Pooled over pixels"),
                      Line2D([], [], marker="o", ls="", mfc="white", mec=INK, mew=1.6, color=INK, label="Pooled, tiles ≤30% oil"),
                      Line2D([], [], marker="s", ls="", color=GREY, label="Mean of per-tile IoU")],
             frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=3)
    style(a, "x"); save(fig, out, "04_large_tile_check.png")


def fig_margin(fu, out):
    f = fu[fu.variant == "vv3"]
    fig, ax = plt.subplots(1, 3, figsize=(13.5, 4.5), sharey=False); fig.subplots_adjust(top=0.76, wspace=0.28)
    title(fig, "What fusion adds over the best single model", "Weighted fusion minus the best of U-Net, DeepLabV3+ and SegFormer, per experiment (positive = fusion better)")
    for a, (k, lab) in zip(ax, MET.items()):
        vals = []
        for e in EXPS:
            g = f[f.exp == e].set_index("method")[k]; vals.append(g["weighted"] - g[["unet", "dlv3p", "segformer"]].max())
        x = np.arange(len(EXPS)); a.bar(x, vals, color=INK, width=0.62); a.axhline(0, color=BASE, lw=1)
        for xi, v in zip(x, vals): a.text(xi, v + (0.0012 if v >= 0 else -0.0012), f"{v:+.3f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=8, color=INK)
        a.set_xticks(x); a.set_xticklabels(["F0", "F1", "F2", "F3", "F4", "Bay", "Dec"], fontsize=9)
        a.set_title(f"{lab}\nbetter in {sum(v > 0 for v in vals)} of 7", loc="left", fontsize=10, color=INK); style(a)
        lo, hi = min(vals + [0]), max(vals + [0]); pad = (hi - lo) * 0.18; a.set_ylim(lo - pad, hi + pad)
    save(fig, out, "05_fusion_margin.png")


def fig_generalization(fu, out):
    f = fu[fu.variant == "vv3"]; ms = ["unet", "dlv3p", "segformer", "weighted"]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.8)); fig.subplots_adjust(top=0.76, wspace=0.22)
    title(fig, "Does it hold up on new places and new dates?", "Five-fold CV (mean, line = fold range) vs the Bayelsa-box hold-out vs training on ≤Oct 2016 and testing on Dec 2016")
    for a, k in zip(ax, ["iou", "iou_le30"]):
        for j, m in enumerate(ms):
            g = f[f.method == m].set_index("exp")[k]; cv = g.reindex(FOLDS)
            xs = np.array([0, 1, 2]) + (j - 1.5) * 0.14; ys = [cv.mean(), g["bay"], g["time"]]
            a.vlines(xs[0], cv.min(), cv.max(), color=COL[m], lw=2, zorder=2)
            a.scatter(xs, ys, s=44, color=COL[m], ec="white", lw=0.8, zorder=3, marker="D" if m == "weighted" else "o")
        a.set_xticks([0, 1, 2]); a.set_xticklabels(["5-fold CV", "Bayelsa box\n(116 pairs)", "Dec 2016\n(134 pairs)"]); a.set_ylabel("IoU")
        a.set_title(MET[k], loc="left", fontsize=10, color=INK); style(a)
    ax[1].legend(handles=[Line2D([], [], marker="D" if m == "weighted" else "o", ls="", color=COL[m], label=NAME[m]) for m in ms], frameon=False, loc="lower center", bbox_to_anchor=(-0.1, 1.12), ncol=4, fontsize=9)
    save(fig, out, "06_generalization.png")


def fig_curves(ep, out):
    e = ep[ep.variant == "vv3"]; fig, ax = plt.subplots(2, 4, figsize=(15, 6.6)); fig.subplots_adjust(top=0.83, hspace=0.45, wspace=0.22)
    title(fig, "Validation IoU while training", "Circle = epoch with the best validation IoU (the checkpoint that was kept). Epochs 0–1 are mostly below the plotted range")
    for a, ex in zip(ax.ravel(), EXPS):
        for m in ["unet", "dlv3p", "segformer"]:
            g = e[(e.exp == ex) & (e.model == m)].sort_values("epoch")
            a.plot(g.epoch, g.val_iou, color=COL[m], lw=1.6); b = g.loc[g.val_iou.idxmax()]; a.scatter([b.epoch], [b.val_iou], s=28, color=COL[m], ec="white", lw=0.8, zorder=3)
        a.set_ylim(0.6, 0.92); a.set_title(EXP_NAME[ex], loc="left", fontsize=10, color=INK); style(a)
        if ex in ("fold0", "fold4"): a.set_ylabel("Validation IoU")
        if ex in ("fold4", "bay", "time"): a.set_xlabel("Epoch")
    last = ax.ravel()[-1]; last.axis("off")
    last.legend(handles=[Line2D([], [], color=COL[m], lw=2, label=NAME[m]) for m in ["unet", "dlv3p", "segformer"]], frameon=False, loc="center", fontsize=10)
    save(fig, out, "07_training_curves.png")


def fig_pr(fu, out):
    f = fu[fu.variant == "vv3"]; fig, a = plt.subplots(figsize=(7.6, 6.2)); fig.subplots_adjust(top=0.82)
    title(fig, "Over- or under-predicting?", "Precision vs recall of each model on each of the 7 test sets (above the diagonal = misses more than it over-calls)")
    for m in ["unet", "dlv3p", "segformer", "weighted"]:
        g = f[f.method == m]; a.scatter(g.recall, g.precision, s=46, color=COL[m], ec="white", lw=0.8, marker="D" if m == "weighted" else "o", zorder=3, label=NAME[m])
    lo, hi = 0.80, 0.98; a.plot([lo, hi], [lo, hi], color=BASE, lw=1, ls=(0, (4, 3))); a.set_xlim(lo, hi); a.set_ylim(lo, hi)
    a.set_xlabel("Recall (share of true oil found)"); a.set_ylabel("Precision (share of predicted oil that is oil)")
    a.legend(frameon=False, loc="lower right"); style(a, "both"); save(fig, out, "08_precision_recall.png")


def fig_ablation(fu, out):
    f = fu[(fu.method == "segformer") & fu.exp.isin(FOLDS)]; vs = [v for v in ["vv3", "vv3_cap50", "vvvh", "vv3_scratch"] if v in set(f.variant)]
    if len(vs) < 2:
        print("ablation figure skipped (only the baseline variant found)"); return
    lab = {"vv3": "Baseline\nVV×3\nImageNet", "vv3_cap50": "Drop >50%\noil tiles\nfrom train", "vvvh": "VV, VH,\nVV−VH\ninput", "vv3_scratch": "No\nImageNet\nweights"}
    fig, ax = plt.subplots(1, 3, figsize=(13.5, 4.8)); fig.subplots_adjust(top=0.74, wspace=0.28)
    title(fig, "Ablations (SegFormer, five folds)", "Each dot is a test fold; the bar is the mean")
    rng = np.random.default_rng(1)
    for a, (k, t) in zip(ax, MET.items()):
        for i, v in enumerate(vs):
            y = f[f.variant == v].set_index("exp").reindex(FOLDS)[k].values
            a.scatter(i + rng.uniform(-0.1, 0.1, len(y)), y, s=26, color=AQUA, ec="white", lw=0.8, zorder=3)
            a.hlines(np.nanmean(y), i - 0.3, i + 0.3, color=INK, lw=2); a.text(i, np.nanmax(y) + 0.004, f"{np.nanmean(y):.3f}", ha="center", fontsize=8.5)
        a.set_xticks(range(len(vs))); a.set_xticklabels([lab[v] for v in vs], fontsize=8.5); a.set_title(t, loc="left", fontsize=10, color=INK); style(a)
    save(fig, out, "09_ablations.png")


def run_results(a):
    out = Path(a.out); d = pd.read_csv(a.folds); d["id"] = d.tile.astype(str) + "_" + d.date
    res = Path(a.results); fu = pd.read_csv(res / "fused.csv"); ep = pd.read_csv(res / "epochs.csv"); runs = pd.read_csv(res / "runs.csv")
    fig_dataset(d, out); fig_design(runs, out); fig_models(fu, out); fig_gap(fu, out); fig_margin(fu, out)
    fig_generalization(fu, out); fig_curves(ep, out); fig_pr(fu, out); fig_ablation(fu, out)


# ------------------------------------------------------------------ predictions mode
def load_exp(cache, runs, exp, variant="vv3"):
    runs = Path(runs); meta = pd.read_csv(Path(cache) / "nga_meta.csv")
    imgs = np.load(Path(cache) / "nga_images.npy", mmap_mode="r"); msks = np.load(Path(cache) / "nga_masks.npy", mmap_mode="r")
    fj = json.loads((runs / f"fuse_{exp}_{variant}.json").read_text())["weighted"]
    ms = list(fj["weights"]); P = {m: np.load(runs / f"{exp}_{m}_{variant}" / "test_probs.npy") for m in ms}
    idx = np.load(runs / f"{exp}_{ms[0]}_{variant}" / "test_idx.npy")
    q = np.rint(sum(fj["weights"][m] * P[m].astype(np.float32) for m in ms)).astype(np.uint8)
    t = int(round(fj["thr"] * 255)); g = np.asarray(msks[idx])
    return meta, imgs, idx, g, q, t, ms, P


def tile_counts(pred, g):
    v = g != 255; pos = g == 1
    return (pred & pos & v).sum((1, 2)), (pred & ~pos & v).sum((1, 2)), (~pred & pos & v).sum((1, 2))


def run_predictions(a):
    out = Path(a.out); meta, imgs, idx, g, q, t, ms, P = load_exp(a.cache, a.runs, a.exp)
    stats = json.loads((Path(a.cache) / "nga_stats.json").read_text()); lo, hi = stats["vv"]["lo"], stats["vv"]["hi"]
    pred = q >= t; tp, fp, fn = tile_counts(pred, g); iou = tp / (tp + fp + fn + 1e-9); oil = meta.oil_frac.values[idx]
    # P1 gallery: worst, median, best (among tiles with >=0.5% oil so the score means something)
    ok = np.where(oil >= 0.005)[0]; o = ok[np.argsort(iou[ok])]; n = len(o)
    pick = list(o[:2]) + list(o[n // 2 - 1: n // 2 + 1]) + list(o[-2:]); tags = ["worst"] * 2 + ["median"] * 2 + ["best"] * 2
    fig, ax = plt.subplots(len(pick), 4, figsize=(11.5, 2.9 * len(pick))); fig.subplots_adjust(top=0.905, hspace=0.16, wspace=0.04)
    title(fig, f"Predictions on {EXP_NAME.get(a.exp, a.exp)} test tiles (weighted fusion)", "Orange outline = label, aqua outline = prediction. Error map: grey = correct oil, orange = false alarm, blue = missed oil", y=0.995)
    for r, (i, tg) in enumerate(zip(pick, tags)):
        v = np.clip((np.asarray(imgs[idx[i], 0], dtype=np.float32) - lo) / (hi - lo), 0, 1); gi, pi = g[i], pred[i]
        err = np.full(gi.shape + (3,), 1.0); tpm, fpm, fnm = (pi & (gi == 1)), (pi & (gi != 1) & (gi != 255)), (~pi & (gi == 1))
        for m_, c in ((tpm, "#c2c2c2"), (fpm, ORANGE), (fnm, BLUE)): err[m_] = matplotlib.colors.to_rgb(c)
        for c, im in enumerate([v, v, v, None]):
            axx = ax[r, c]; axx.axis("off")
            if c < 3: axx.imshow(v, cmap="gray", vmin=0, vmax=1)
            if c == 1: axx.contour(gi == 1, [0.5], colors=ORANGE, linewidths=1.0)
            if c == 2: axx.contour(pi, [0.5], colors=AQUA, linewidths=1.0)
            if c == 3: axx.imshow(err)
        ax[r, 0].set_title(f"{meta.id[idx[i]]}  ·  {tg}  ·  IoU {iou[i]:.2f}  ·  oil {oil[i]:.1%}", loc="left", fontsize=8.5, color=INK)
    for c, t_ in enumerate(["VV (dB, clipped)", "Label", "Prediction", "Errors"]): ax[0, c].text(0.5, 1.2, t_, transform=ax[0, c].transAxes, ha="center", fontsize=9, color=SUB)
    save(fig, out, f"P1_gallery_{a.exp}.png")
    # P2 per-tile IoU vs oil share
    fig, ax2 = plt.subplots(figsize=(8, 5.2)); fig.subplots_adjust(top=0.84)
    title(fig, "Where does it fail?", f"Per-tile IoU against the share of the tile labelled oil ({EXP_NAME.get(a.exp, a.exp)} test tiles)")
    ax2.scatter(np.clip(oil, 1e-4, 1), iou, s=14, color=INK, alpha=0.6, lw=0); ax2.set_xscale("log"); ax2.set_xlabel("Share of tile labelled oil (log scale)"); ax2.set_ylabel("Tile IoU"); style(ax2, "both")
    save(fig, out, f"P2_iou_vs_oil_share_{a.exp}.png")
    # P3 threshold sweep of pooled IoU on the test set (diagnostic only)
    fig, ax3 = plt.subplots(figsize=(8, 5)); fig.subplots_adjust(top=0.84)
    title(fig, "Sensitivity to the decision threshold", "Pooled IoU on the test tiles (diagnostic; the real threshold was chosen on the validation fold)")
    ths = np.arange(10, 246, 5)
    def sweep(qq):
        out_ = []
        for th in ths:
            tp_, fp_, fn_ = tile_counts(qq >= th, g); out_.append(tp_.sum() / (tp_.sum() + fp_.sum() + fn_.sum() + 1e-9))
        return out_
    for m in ms: ax3.plot(ths / 255, sweep(P[m]), color=COL[m], lw=1.6, label=NAME[m])
    ax3.plot(ths / 255, sweep(q), color=INK, lw=2, label="Weighted fusion"); ax3.axvline(t / 255, color=INK, lw=0.9, ls=(0, (4, 3)))
    ax3.set_xlabel("Probability threshold"); ax3.set_ylabel("Pooled IoU"); ax3.legend(frameon=False, loc="center left", bbox_to_anchor=(1.01, 0.5)); fig.subplots_adjust(right=0.78); style(ax3)
    save(fig, out, f"P3_threshold_sweep_{a.exp}.png")
    # P4 IoU by spill-size bin
    edges = [0, .01, .05, .15, .30, 1.0001]; labs = ["≤1%", "1–5%", "5–15%", "15–30%", ">30%"]; b = np.digitize(oil, edges[1:-1])
    fig, ax4 = plt.subplots(figsize=(8, 4.6)); fig.subplots_adjust(top=0.82)
    title(fig, "Accuracy by spill size", "Pooled IoU of the fused prediction, tiles grouped by how much of the tile is labelled oil")
    vals, cnt = [], []
    for k_ in range(len(labs)):
        s_ = b == k_; cnt.append(int(s_.sum())); vals.append(tp[s_].sum() / (tp[s_].sum() + fp[s_].sum() + fn[s_].sum() + 1e-9) if s_.any() else np.nan)
    ax4.bar(range(len(labs)), vals, color=BLUE, width=0.62)
    for i_, (v_, c_) in enumerate(zip(vals, cnt)): ax4.text(i_, (0 if np.isnan(v_) else v_) + 0.015, f"{v_:.2f}\n(n={c_})", ha="center", fontsize=8.5)
    ax4.set_xticks(range(len(labs))); ax4.set_xticklabels(labs); ax4.set_ylim(0, 1.1); ax4.set_xlabel("Share of tile labelled oil"); ax4.set_ylabel("Pooled IoU"); style(ax4)
    save(fig, out, f"P4_iou_by_size_{a.exp}.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("results"); r.add_argument("--results", default="results"); r.add_argument("--folds", default="nga_folds.csv"); r.add_argument("--out", default="figures")
    p = sub.add_parser("predictions"); p.add_argument("--cache", required=True); p.add_argument("--runs", required=True); p.add_argument("--exp", default="fold0"); p.add_argument("--out", default="figures")
    a = ap.parse_args(); run_results(a) if a.cmd == "results" else run_predictions(a)
