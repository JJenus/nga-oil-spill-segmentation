"""Does the headline score survive removing doubtful tiles? And what happens on tiles with (almost) no oil?

  python analysis/rescore.py --cache <cache dir> --runs results/pulled_heavy/<label> --exp bay [--audit results/label_audit_candidates.csv]

Needs the predictions pulled with  pull_results.py --predictions  and the data cache. Writes results/rescore_<exp>.csv.
The fusion row uses the validation-chosen weights and threshold (as in the charts); single-model rows use a fixed threshold of 0.5.
Tiles are removed from the SCORING only; nothing is retrained, so this tests how much the doubtful tiles flatter the score.
"""
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_figures import load_exp, tile_counts  # noqa: E402


def iou_of(tp, fp, fn, keep):
    k = np.asarray(keep)
    return float(tp[k].sum() / max(tp[k].sum() + fp[k].sum() + fn[k].sum(), 1)) if k.any() else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True); ap.add_argument("--runs", required=True); ap.add_argument("--exp", required=True)
    ap.add_argument("--audit", default="results/label_audit_candidates.csv"); ap.add_argument("--out", default="results")
    a = ap.parse_args()
    meta, imgs, idx, g, q, t, ms, P = load_exp(a.cache, a.runs, a.exp)
    ids = meta.id.values[idx]; oil = meta.oil_frac.values[idx]
    flagged = set(pd.read_csv(a.audit).id) if Path(a.audit).exists() else set()
    flag2 = set(pd.read_csv(a.audit).query("n_flags >= 2").id) if Path(a.audit).exists() else set()
    f1 = np.array([i in flagged for i in ids]); f2 = np.array([i in flag2 for i in ids])
    subsets = {"all test tiles": np.ones(len(idx), bool), "without tiles >50% oil": oil <= 0.5, "without tiles >30% oil": oil <= 0.3,
               "without audit-flagged (any flag)": ~f1, "without audit-flagged (2+ flags)": ~f2}
    rows = []
    for name, pred in [(m, P[m] >= int(round(255 * 0.5))) for m in ms] + [("weighted fusion", q >= t)]:
        pred = np.asarray(pred); tp, fp, fn = tile_counts(pred, g)
        r = dict(exp=a.exp, method=name)
        for sname, keep in subsets.items(): r[sname] = iou_of(tp, fp, fn, keep)
        r["n_tiles"] = len(idx); r["n_flagged_in_test"] = int(f1.sum())
        # tiles with essentially no oil: any predicted oil there is a false alarm (many are edge slivers, so this is a weak test)
        e = oil < 0.001; valid = g != 255
        r["empty_tiles"] = int(e.sum()); r["empty_tiles_with_any_prediction"] = int(((fp > 0) & e).sum())
        r["false_alarm_px_per_empty_tile"] = float(fp[e].sum() / max(e.sum(), 1)) if e.any() else float("nan")
        r["empty_tile_pixels_flagged_pct"] = float(100 * fp[e].sum() / max(valid[e].sum(), 1)) if e.any() else float("nan")
        rows.append(r)
    df = pd.DataFrame(rows); Path(a.out).mkdir(exist_ok=True); df.to_csv(Path(a.out) / f"rescore_{a.exp}.csv", index=False)
    pd.set_option("display.width", 200); print(df.round(3).T.to_string(header=False))


if __name__ == "__main__":
    main()
