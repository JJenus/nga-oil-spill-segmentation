"""Rank image-mask pairs whose labels deserve a human look. Uses only nga_folds.csv (no images needed).

  python analysis/audit_candidates.py nga_folds.csv            -> results/label_audit_candidates.csv

Flags (a flag is a reason to look, not proof of a bad label):
  big_oil     more than 50% of the tile is labelled oil
  dark_scene  the whole image is among the darkest 10% (mean VV) AND >=20% is labelled oil: possible calm-water patch
  persistent  the location has >=4 dates and EVERY date has >=2% oil: a slick present on every visit is implausible
  seen        looked at by eye in the prediction galleries and found suspicious (edit SEEN below)
"""
import sys
from pathlib import Path
import pandas as pd

SEEN = {"2687_2016_02_16", "2687_2016_06_03", "2686_2016_02_16", "1577_2015_10_07", "1626_2016_12_19"}

d = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else "nga_folds.csv")
d["id"] = d.tile.astype(str) + "_" + d.date
d = d[d.oil_frac.notna()].copy()
g = d.groupby("tile").oil_frac.agg(n_dates="size", min_oil="min")
d = d.join(g, on="tile")
dark_cut = d.b1_mean.quantile(0.10)
d["big_oil"] = d.oil_frac > 0.50
d["dark_scene"] = (d.b1_mean <= dark_cut) & (d.oil_frac >= 0.20)
d["persistent"] = (d.n_dates >= 4) & (d.min_oil >= 0.02)
d["seen"] = d.id.isin(SEEN)
flags = ["big_oil", "dark_scene", "persistent", "seen"]
d["n_flags"] = d[flags].sum(axis=1)
out = d[d.n_flags > 0].sort_values(["n_flags", "oil_frac"], ascending=False)
cols = ["id", "tile", "date", "lon", "lat", "oil_frac", "b1_mean", "n_dates", "fold", "bayelsa"] + flags + ["n_flags"]
Path("results").mkdir(exist_ok=True); out[cols].to_csv("results/label_audit_candidates.csv", index=False)
print(f"{len(d)} pairs; darkest-10% cut-off mean VV {dark_cut:.2f} dB")
print(d[flags].sum().to_string())
print(f"{len(out)} pairs flagged, {(out.n_flags >= 2).sum()} with two or more flags")
print(f"share of all labelled oil pixels in flagged pairs (by oil_frac): {out.oil_frac.sum() / d.oil_frac.sum():.1%}")
print(out[cols[:8] + ["n_flags"]].head(12).round(3).to_string(index=False))
