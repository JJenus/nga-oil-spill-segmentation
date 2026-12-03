import glob, os, sys
import numpy as np, rasterio, csv
from rasterio.warp import transform_bounds

root = sys.argv[1]
rows, pool = [], [[], []]
files = sorted(glob.glob(f"{root}/**/images/*.tif", recursive=True))
for ip in files:
    d = os.path.dirname(os.path.dirname(ip))
    mp = os.path.join(d, "masks", os.path.basename(ip))
    with rasterio.open(ip) as s:
        a = s.read().astype("float32"); desc = s.descriptions
        w, so, e, n = transform_bounds(s.crs, "EPSG:4326", *s.bounds)
        crs = str(s.crs)
    with rasterio.open(mp) as s:
        m = s.read(1)
    fa = np.where(np.isfinite(a), a, np.nan)
    r = dict(path=ip, date=os.path.basename(d), tile=os.path.basename(ip).split("_")[0],
             crs=crs, bands=a.shape[0], h=a.shape[1], w=a.shape[2],
             lon=(w + e) / 2, lat=(so + n) / 2, nonfinite=int((~np.isfinite(a)).sum()),
             oil_frac=float((m == 1).mean()), mask_vals=str(np.unique(m).tolist()))
    for b in range(min(2, a.shape[0])):
        r[f"b{b+1}_mean"] = float(np.nanmean(fa[b]))
        pool[b].append(fa[b, ::16, ::16].ravel())
    rows.append(r)

with open("manifest.csv", "w", newline="") as f:
    wr = csv.DictWriter(f, fieldnames=sorted({k for r in rows for k in r}))
    wr.writeheader(); wr.writerows(rows)

of = np.array([r["oil_frac"] for r in rows])
print("files", len(rows), "| crs", {r["crs"] for r in rows}, "| bands", {r["bands"] for r in rows})
print("shapes", {(r["h"], r["w"]) for r in rows}, "| mask values", {r["mask_vals"] for r in rows})
print("band descriptions (first file):", desc)
print("non-finite pixels total:", sum(r["nonfinite"] for r in rows))
print("oil fraction min/median/mean/max:", of.min(), np.median(of), of.mean(), of.max(), "| zero-oil tiles:", int((of == 0).sum()))
print("lon range", min(r["lon"] for r in rows), max(r["lon"] for r in rows),
      "| lat range", min(r["lat"] for r in rows), max(r["lat"] for r in rows))
for b in range(2):
    if pool[b]:
        v = np.concatenate(pool[b])
        print(f"band {b+1} pooled percentiles 0.5/1/50/99/99.5:", np.nanpercentile(v, [0.5, 1, 50, 99, 99.5]).round(2),
              "mean of tile means:", round(float(np.mean([r[f"b{b+1}_mean"] for r in rows])), 2))
