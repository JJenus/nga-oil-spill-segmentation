"""Turn Kaggle run logs (text saved from the log viewer) into tidy CSVs under results/.

  python analysis/parse_logs.py results/raw_logs/*.txt            (writes results/*.csv)

Outputs
  runs.csv            one row per trained model: sizes, epochs run, best epoch, scores at threshold 0.5
  epochs.csv          per-epoch loss and validation IoU / F1
  fused.csv           per experiment and method: pooled IoU, F1, precision, recall, IoU/tile, IoU<=30%
  fusion_settings.csv fusion weights, post-processing choice, 95% CI of the final method's pooled IoU

"variant" = input mode + tag, e.g. vv3 (baseline), vv3_cap50, vvvh, vv3_scratch.
Nothing here is typed in by hand: every number comes from the log text.
"""
import ast, re, sys
from pathlib import Path
import pandas as pd

ANSI = re.compile(r"\x1b\[[0-9;]*m")
PREFIX = re.compile(r"^\s*[\d.]+s\t\d+\t")                 # "1372.8s<TAB>131<TAB>" added by the log viewer
EXP = r"(fold\d|bay|time)"
RUN = re.compile(rf"^{EXP}_(unet|dlv3p|segformer)_(vv3|vvvh)(\S*): train (\d+)\s+val (\d+)\s+test (\d+)")
EP = re.compile(r"^ep (\d+) loss ([\d.]+)\s+val IoU ([\d.]+)\s+F1 ([\d.]+)")
END = re.compile(rf"^{EXP}_(unet|dlv3p|segformer)_(vv3|vvvh)(\S*) @0\.5\s+val IoU ([\d.]+)\s+test IoU ([\d.]+)")
FUSE = re.compile(rf"^{EXP} (vv3|vvvh)(\S*)\s+\(thresholds")
ROW = re.compile(r"^(unet|dlv3p|segformer|average|weighted\+post|weighted)\s+" + r"\s+".join([r"([\d.]+)"] * 6) + r"\s*$")
SET = re.compile(r"^weights (\{.*?\}) \| post \((\d), (\d+)\) \| IoU 95% CI \[([\d.]+) ([\d.]+)\]")


def variant(inp, tag):
    return inp + tag


def parse(paths):
    runs, epochs, fused, settings = [], [], [], []
    cur, fuse_ctx = None, None
    for p in paths:
        for raw in Path(p).read_text(errors="replace").splitlines():
            line = PREFIX.sub("", ANSI.sub("", raw)).rstrip()
            if m := RUN.match(line):
                exp, model, inp, tag, ntr, nva, nte = m.groups()
                cur = dict(exp=exp, variant=variant(inp, tag), model=model, n_train=int(ntr), n_val=int(nva),
                           n_test=int(nte), early_stopped=False, source=Path(p).name)
                runs.append(cur)
            elif (m := EP.match(line)) and cur:
                epochs.append(dict(exp=cur["exp"], variant=cur["variant"], model=cur["model"], epoch=int(m[1]),
                                   loss=float(m[2]), val_iou=float(m[3]), val_f1=float(m[4])))
            elif line == "early stop" and cur:
                cur["early_stopped"] = True
            elif (m := END.match(line)):
                exp, model, inp, tag, v, t = m.groups()
                for r in reversed(runs):
                    if (r["exp"], r["variant"], r["model"]) == (exp, variant(inp, tag), model):
                        r["val_iou_at_0.5_tta"], r["test_iou_at_0.5_tta"] = float(v), float(t)
                        break
            elif (m := FUSE.match(line)):
                fuse_ctx = (m[1], variant(m[2], m[3]))
            elif fuse_ctx and (m := ROW.match(line)):
                fused.append(dict(exp=fuse_ctx[0], variant=fuse_ctx[1], method=m[1],
                                  **dict(zip(["iou", "f1", "precision", "recall", "iou_img", "iou_le30"], map(float, m.groups()[1:])))))
            elif fuse_ctx and (m := SET.match(line)):
                w = ast.literal_eval(m[1])
                settings.append(dict(exp=fuse_ctx[0], variant=fuse_ctx[1], **{f"w_{k}": v for k, v in w.items()},
                                     opening=int(m[2]), min_area=int(m[3]), ci_lo=float(m[4]), ci_hi=float(m[5])))
                fuse_ctx = None
    ep = pd.DataFrame(epochs).drop_duplicates(["exp", "variant", "model", "epoch"])
    rn = pd.DataFrame(runs).drop_duplicates(["exp", "variant", "model"], keep="last")
    best = ep.loc[ep.groupby(["exp", "variant", "model"]).val_iou.idxmax()][["exp", "variant", "model", "epoch", "val_iou"]]
    best.columns = ["exp", "variant", "model", "best_epoch", "best_val_iou_no_tta"]
    last = ep.groupby(["exp", "variant", "model"]).epoch.max().rename("epochs_run").reset_index()
    rn = rn.merge(last, on=["exp", "variant", "model"], how="left").merge(best, on=["exp", "variant", "model"], how="left")
    rn["epochs_run"] += 1
    fu = pd.DataFrame(fused).drop_duplicates(["exp", "variant", "method"], keep="last")
    st = pd.DataFrame(settings).drop_duplicates(["exp", "variant"], keep="last")
    return rn, ep, fu, st


if __name__ == "__main__":
    files = sys.argv[1:] or sorted(map(str, Path("results/raw_logs").glob("*.txt")))
    rn, ep, fu, st = parse(files)
    out = Path("results"); out.mkdir(exist_ok=True)
    for name, df in (("runs", rn), ("epochs", ep), ("fused", fu), ("fusion_settings", st)):
        df.to_csv(out / f"{name}.csv", index=False)
        print(f"{name}.csv: {len(df)} rows")
