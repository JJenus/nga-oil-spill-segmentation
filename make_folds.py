"""Build leak-free spatial folds from manifest.csv -> nga_folds.csv

Tiles sit on a contiguous ~5.14 km grid (neighbouring tiles touch), so a random split leaks.
Every tile ID is one fixed location; all of its dates go to the same fold.
Roles per experiment: train / val / test / buffer (buffer = unused ring around held-out tiles).

Run:  uv run --with pandas --with numpy --with scikit-learn python make_folds.py manifest.csv
"""
import sys
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

SRC = sys.argv[1] if len(sys.argv) > 1 else "manifest.csv"
N_FOLDS, N_BLOCKS, TRIALS = 5, 40, 300
BUFFER_KM = 7.6          # > one tile diagonal (7.27 km): drops the ring of touching tiles
BAY = dict(lat=(4.2, 5.4), lon=(5.3, 6.7))   # rough Bayelsa box, for a regional hold-out

df = pd.read_csv(SRC)
df["id"] = df.tile.astype(str) + "_" + df.date
lat0 = np.deg2rad(df.lat.mean())
df["x"] = df.lon * 111.32 * np.cos(lat0)
df["y"] = df.lat * 110.57

t = df.groupby("tile").agg(x=("x", "first"), y=("y", "first"), lon=("lon", "first"),
                           lat=("lat", "first"), n=("id", "size"),
                           oil=("oil_frac", "mean")).reset_index()
xy = t[["x", "y"]].values
D = np.sqrt(((xy[:, None] - xy[None]) ** 2).sum(-1))
t["bayelsa"] = t.lat.between(*BAY["lat"]) & t.lon.between(*BAY["lon"])

def assign(seed):
    """KMeans spatial blocks -> balanced folds (largest block to the lightest fold)."""
    lab = KMeans(N_BLOCKS, n_init=1, random_state=seed).fit_predict(xy)
    blk = pd.DataFrame({"b": lab, "n": t.n, "o": t.oil * t.n, "by": t.bayelsa * t.n}).groupby("b").sum()
    load, oil, by = np.zeros(N_FOLDS), np.zeros(N_FOLDS), np.zeros(N_FOLDS)
    f_of = {}
    for b in blk.sort_values("n", ascending=False).index:
        f = int(np.argmin(load)); f_of[b] = f
        load[f] += blk.n[b]; oil[f] += blk.o[b]; by[f] += blk.by[b]
    score = load.std() / load.mean() + 3 * (oil / load).std() / (oil / load).mean() + (by.std() / (by.mean() + 1))
    return score, lab, f_of

best = min((assign(s) for s in range(TRIALS)), key=lambda r: r[0])
_, lab, f_of = best
t["block"] = lab
t["fold"] = [f_of[b] for b in lab]

def roles(test_mask, val_mask):
    """role per tile: test/val held out, buffer ring dropped from the others, rest train."""
    r = np.full(len(t), "train", dtype=object)
    near_test = (D[:, test_mask] < BUFFER_KM).any(1) & ~test_mask
    near_heldout = (D[:, test_mask | val_mask] < BUFFER_KM).any(1) & ~(test_mask | val_mask)
    r[near_heldout] = "buffer"
    r[val_mask & ~near_test] = "val"
    r[val_mask & near_test] = "buffer"
    r[test_mask] = "test"
    return r

for k in range(N_FOLDS):
    t[f"role_{k}"] = roles((t.fold == k).values, (t.fold == (k + 1) % N_FOLDS).values)
# regional hold-out: test on Bayelsa tiles, validate on fold 0 tiles that are not Bayelsa
bay = t.bayelsa.values
t["role_bay"] = roles(bay, ((t.fold == 0) & ~t.bayelsa).values)

keep = ["tile", "block", "fold", "bayelsa"] + [f"role_{k}" for k in range(N_FOLDS)] + ["role_bay"]
out = df.drop(columns=["x", "y"]).merge(t[keep], on="tile")
d = pd.to_datetime(out.date, format="%Y_%m_%d")
out["time_split"] = np.where(d < "2016-11-01", "train", np.where(d >= "2016-12-01", "test", "gap"))
out.to_csv("nga_folds.csv", index=False)

print(f"tiles {len(t)}  pairs {len(out)}  blocks {N_BLOCKS}  best-score {best[0]:.3f}")
print("\nper fold (all dates of a tile share a fold):")
g = out.groupby("fold").agg(pairs=("id", "size"), tiles=("tile", "nunique"), oil=("oil_frac", "mean"), bayelsa=("bayelsa", "sum"))
print(g.round(4).to_string())
print("\nrole counts in pairs (train/val/test/buffer):")
for c in [f"role_{k}" for k in range(N_FOLDS)] + ["role_bay"]:
    print(c, out[c].value_counts().reindex(["train", "val", "test", "buffer"]).fillna(0).astype(int).to_dict())
print("\ntime split:", out.time_split.value_counts().to_dict())
tr = set(out[out.time_split == "train"].tile); te = set(out[out.time_split == "test"].tile)
print("Dec-2016 test tiles already seen in train period:", len(te & tr), "of", len(te), "(location leakage; tests time shift only)")
# sanity: no test tile touches a train tile
for k in range(N_FOLDS):
    te_m = (t[f"role_{k}"] == "test").values; tr_m = (t[f"role_{k}"] == "train").values
    assert D[np.ix_(te_m, tr_m)].min() >= BUFFER_KM, "leak between test and train"
print("checked: min km between any test and train tile >= buffer for every fold")
