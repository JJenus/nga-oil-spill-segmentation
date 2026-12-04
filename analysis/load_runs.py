"""Build the results tables straight from a training output folder (no log text needed).

  python analysis/load_runs.py --runs /kaggle/working/runs --into results

Reads   <runs>/<exp>_<model>_<input><tag>/{log.csv,done.json}   and   <runs>/fuse_<exp>_<input><tag>.json
Writes  results/{runs,epochs,fused,fusion_settings}.csv  (same columns as parse_logs.py).
Rows already in results/ (e.g. from earlier Kaggle versions parsed from saved logs) are kept;
rows for the same experiment/variant/model from this folder replace them.
"""
import argparse, json, re
from pathlib import Path
import pandas as pd

RUN = re.compile(r"^(fold\d|bay|time)_(unet|dlv3p|segformer)_(vv3|vvvh)(.*)$")
FUSE = re.compile(r"^fuse_(fold\d|bay|time)_(vv3|vvvh)(.*)\.json$")


def load(runs):
    rn, ep, fu, st = [], [], [], []
    for d in sorted(Path(runs).iterdir()):
        if d.is_dir() and (m := RUN.match(d.name)) and (d / "done.json").exists():
            exp, model, inp, tag = m.groups(); v = inp + tag; j = json.loads((d / "done.json").read_text()); lg = pd.read_csv(d / "log.csv")
            for _, r in lg.iterrows():
                ep.append(dict(exp=exp, variant=v, model=model, epoch=int(r.epoch), loss=r.loss, val_iou=r.val_iou, val_f1=r.val_f1))
            rn.append(dict(exp=exp, variant=v, model=model, n_train=j.get("n_train"), n_val=j.get("n_val"), n_test=j.get("n_test"),
                           early_stopped=len(lg) < j["args"].get("epochs", 10**9), source=d.name,
                           **{"val_iou_at_0.5_tta": j["at_0p5"]["val"]["iou"], "test_iou_at_0.5_tta": j["at_0p5"]["test"]["iou"]},
                           epochs_run=len(lg), best_epoch=int(lg.val_iou.idxmax()), best_val_iou_no_tta=lg.val_iou.max()))
    for f in sorted(Path(runs).glob("fuse_*.json")):
        if m := FUSE.match(f.name):
            exp, inp, tag = m.groups(); v = inp + tag; j = json.loads(f.read_text())
            for meth, r in j.items():
                fu.append(dict(exp=exp, variant=v, method=meth, **{k: r.get(k) for k in ["iou", "f1", "precision", "recall", "iou_img", "iou_le30"]}))
            w, p = j["weighted"]["weights"], j["weighted+post"]
            st.append(dict(exp=exp, variant=v, **{f"w_{k}": x for k, x in w.items()}, opening=p["opening"], min_area=p["min_area"],
                           ci_lo=p["iou_ci95"][0], ci_hi=p["iou_ci95"][1]))
    return [pd.DataFrame(x) for x in (rn, ep, fu, st)]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--runs", required=True); ap.add_argument("--into", default="results"); a = ap.parse_args()
    out = Path(a.into); out.mkdir(exist_ok=True)
    keys = dict(runs=["exp", "variant", "model"], epochs=["exp", "variant", "model", "epoch"], fused=["exp", "variant", "method"], fusion_settings=["exp", "variant"])
    for (name, new) in zip(keys, load(a.runs)):
        f = out / f"{name}.csv"
        old = pd.read_csv(f) if f.exists() else pd.DataFrame()
        df = pd.concat([old, new]).drop_duplicates(keys[name], keep="last") if len(new) else old
        df.to_csv(f, index=False); print(f"{name}.csv: {len(df)} rows ({len(new)} from {a.runs})")
