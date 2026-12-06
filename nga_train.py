"""NGA-Spill oil segmentation: U-Net / DeepLabV3+ / SegFormer on spatial folds, weighted fusion, metrics.

Kaggle (Internet on, GPU on):
  !pip install -q segmentation-models-pytorch
  !python nga_train.py train --data /kaggle/input/nga-cache --out /kaggle/working/runs --exp fold0 --model unet
  !python nga_train.py all   --data /kaggle/input/nga-cache --out /kaggle/working/runs --exps fold0,fold1,fold2,fold3,fold4
  !python nga_train.py report --out /kaggle/working/runs

Experiments (--exp): fold0..fold4 = spatial 5-fold CV, bay = hold out the Bayelsa box, time = train <= Oct 2016, test Dec 2016.
Roles come from nga_meta.csv (train / val / test; buffer rows are never used). Finished runs are skipped, so a
killed session can simply be re-run.
"""
import argparse, copy, itertools, json, math, os
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

S, PAD = 515, 544                      # tile size; padded to a multiple of 32 for evaluation
MODELS = ("unet", "dlv3p", "segformer")
IM_MEAN, IM_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


# ----------------------------------------------------------------------------- data
def load_data(d):
    d = Path(d)
    return (np.load(d / "nga_images.npy", mmap_mode="r"), np.load(d / "nga_masks.npy", mmap_mode="r"),
            pd.read_csv(d / "nga_meta.csv"), json.loads((d / "nga_stats.json").read_text()))


def split_idx(meta, exp):
    if exp.startswith("fold"):
        role = meta[f"role_{exp[4:]}"].values
    elif exp == "bay":
        role = meta.role_bay.values
    elif exp == "time":
        role = np.where(meta.time_split == "train", np.where(meta.fold == 0, "val", "train"),
                        np.where(meta.time_split == "test", "test", "buffer"))
    else:
        raise ValueError(exp)
    return {r: np.where((role == r) & meta.use.values)[0] for r in ("train", "val", "test")}


def make_input(x_db, stats, mode):
    """(B,2,H,W) dB -> (B,3,H,W) ImageNet-normalised. vv3 = VV copied x3, vvvh = [VV, VH, VV-VH]."""
    def nrm(v, k):
        lo, hi = stats[k]["lo"], stats[k]["hi"]
        return (v.clamp(lo, hi) - lo) / (hi - lo)
    vv, vh = x_db[:, 0], x_db[:, 1]
    ch = [nrm(vv, "vv")] * 3 if mode == "vv3" else [nrm(vv, "vv"), nrm(vh, "vh"), nrm(vv - vh, "dr")]
    x = torch.stack(ch, 1)
    m = torch.tensor(IM_MEAN, device=x.device).view(1, 3, 1, 1)
    s = torch.tensor(IM_STD, device=x.device).view(1, 3, 1, 1)
    return (x - m) / s


class TrainDS(Dataset):
    """Random crops (half of them forced to contain oil), flips and 90-degree rotations."""
    def __init__(self, imgs, msks, idx, crop, p_pos=0.5):
        self.imgs, self.msks, self.idx, self.c, self.p = imgs, msks, idx, crop, p_pos

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, k):
        i, c = self.idx[k], self.c
        x = np.asarray(self.imgs[i], dtype=np.float32)
        m = np.asarray(self.msks[i])
        y0, x0 = np.random.randint(0, S - c + 1, 2)
        if np.random.rand() < self.p:
            pos = np.argwhere(m == 1)
            if len(pos):
                py, px = pos[np.random.randint(len(pos))]
                y0 = int(np.clip(py - np.random.randint(c), 0, S - c))
                x0 = int(np.clip(px - np.random.randint(c), 0, S - c))
        x, m = x[:, y0:y0 + c, x0:x0 + c], m[y0:y0 + c, x0:x0 + c]
        if np.random.rand() < 0.5: x, m = x[:, :, ::-1], m[:, ::-1]
        if np.random.rand() < 0.5: x, m = x[:, ::-1], m[::-1]
        r = np.random.randint(4)
        x, m = np.rot90(x, r, axes=(1, 2)), np.rot90(m, r)
        return torch.from_numpy(np.ascontiguousarray(x)), torch.from_numpy(np.ascontiguousarray(m))


def augment_db(x, a):
    """Calibration-like dB offset + optional extra multiplicative (gamma) speckle, done on the GPU."""
    B = x.shape[0]
    x = x + (torch.rand(B, 1, 1, 1, device=x.device) * 2 - 1) * a.db_off
    if a.speckle > 0:
        sel = (torch.rand(B, 1, 1, 1, device=x.device) < a.speckle).float()
        L = torch.empty(B, 1, 1, 1, device=x.device).uniform_(8, 40).expand_as(x)
        g = torch.distributions.Gamma(L, L).sample()
        x = x + sel * 10 * torch.log10(g.clamp_min(1e-3))
    return x


# ----------------------------------------------------------------------------- models
class SegFormerWrap(nn.Module):
    def __init__(self, name, pretrained):
        super().__init__()
        from transformers import SegformerConfig, SegformerForSemanticSegmentation as SF
        if name == "tiny-random":      # offline smoke test only
            self.m = SF(SegformerConfig(num_labels=1, depths=[1, 1, 1, 1], hidden_sizes=[8, 16, 32, 64],
                                        num_attention_heads=[1, 1, 2, 2], decoder_hidden_size=32,
                                        sr_ratios=[8, 4, 2, 1]))
        elif pretrained:
            self.m = SF.from_pretrained(name, num_labels=1, ignore_mismatched_sizes=True)
        else:
            self.m = SF(SegformerConfig.from_pretrained(name, num_labels=1))

    def forward(self, x):
        y = self.m(pixel_values=x).logits
        return F.interpolate(y, size=x.shape[-2:], mode="bilinear", align_corners=False)

    def encoder_parameters(self):
        return self.m.segformer.parameters()


def build_model(a):
    import segmentation_models_pytorch as smp
    w = "imagenet" if a.pretrained else None
    if a.model == "unet":
        return smp.Unet(a.encoder, encoder_weights=w, in_channels=3, classes=1)
    if a.model == "dlv3p":
        return smp.DeepLabV3Plus(a.encoder, encoder_weights=w, in_channels=3, classes=1)
    return SegFormerWrap(a.segformer, a.pretrained)


def enc_params(model):
    return list(model.encoder_parameters() if hasattr(model, "encoder_parameters") else model.encoder.parameters())


# ----------------------------------------------------------------------------- loss / metrics
def seg_loss(logit, m):
    valid = (m != 255).float()[:, None]
    y = (m == 1).float()[:, None]
    bce = (F.binary_cross_entropy_with_logits(logit, y, reduction="none") * valid).sum() / valid.sum().clamp_min(1)
    p = torch.sigmoid(logit) * valid
    inter, den = (p * y).sum((1, 2, 3)), p.sum((1, 2, 3)) + y.sum((1, 2, 3))
    return bce + (1 - (2 * inter + 1) / (den + 1)).mean()


def confusion(q, g, t):
    """Per-image tp/fp/fn. q uint8 probabilities, g mask (255 ignored), pred = q >= t (t in 0..255)."""
    v, pos, pred = g != 255, g == 1, q >= t
    return ((pred & pos & v).sum((1, 2)), (pred & ~pos & v).sum((1, 2)), (~pred & pos & v).sum((1, 2)))


def scores(tp, fp, fn):
    tp, fp, fn = float(np.sum(tp)), float(np.sum(fp)), float(np.sum(fn))
    e = 1e-9
    return dict(iou=tp / (tp + fp + fn + e), f1=2 * tp / (2 * tp + fp + fn + e),   # pixel-wise Dice == F1
                precision=tp / (tp + fp + e), recall=tp / (tp + fn + e))


@torch.no_grad()
def predict(model, imgs, idx, stats, mode, dev, bs=8, tta=True):
    model.eval()
    out = np.zeros((len(idx), S, S), np.uint8)
    for s in range(0, len(idx), bs):
        b = idx[s:s + bs]
        x = torch.from_numpy(np.stack([np.asarray(imgs[i], dtype=np.float32) for i in b])).to(dev)
        x = F.pad(make_input(x, stats, mode), (0, PAD - S, 0, PAD - S), mode="reflect")
        with torch.autocast(device_type=dev.type, enabled=dev.type == "cuda"):
            p = torch.sigmoid(model(x).float())
            if tta:
                p = (p + torch.sigmoid(model(x.flip(-1)).float()).flip(-1)) / 2
        out[s:s + len(b)] = (p[:, 0, :S, :S] * 255).round().clamp(0, 255).byte().cpu().numpy()
    return out


# ----------------------------------------------------------------------------- train
def run_dir(a):
    return Path(a.out) / f"{a.exp}_{a.model}_{a.input}{a.tag}"


def env_info():
    """Versions that can change results; printed at the start of every run and saved in done.json."""
    import platform, importlib
    d = dict(python=platform.python_version(), torch=torch.__version__, numpy=np.__version__, pandas=pd.__version__, cuda=torch.version.cuda,
             gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu")
    for k, mod in (("segmentation_models_pytorch", "segmentation_models_pytorch"), ("transformers", "transformers"), ("timm", "timm")):
        try: d[k] = importlib.import_module(mod).__version__
        except Exception: d[k] = None
    return d


def code_blob_sha1():
    """Git blob hash of this file. Find the commit with: git log --all --find-object=<hash> -- nga_train.py"""
    import hashlib
    b = Path(__file__).read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(b) + b).hexdigest()


def train(a):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cuda = dev.type == "cuda"
    run = run_dir(a)
    if (run / "done.json").exists():
        print("skip (done):", run.name); return
    run.mkdir(parents=True, exist_ok=True)
    imgs, msks, meta, stats = load_data(a.data)
    sp = split_idx(meta, a.exp)
    tr, va, te = sp["train"], sp["val"], sp["test"]
    tr = tr[meta.oil_frac.values[tr] <= a.max_train_oil]        # optional: drop tiles that are mostly "oil"
    print(f"{run.name}: train {len(tr)}  val {len(va)}  test {len(te)}  device {dev}", flush=True)
    ENV = env_info(); ENV['nga_train_blob_sha1'] = code_blob_sha1(); print("env", ENV, flush=True)
    torch.manual_seed(a.seed); np.random.seed(a.seed)

    tiles = meta.tile.values[tr]
    cnt = pd.Series(tiles).map(pd.Series(tiles).value_counts()).values
    sampler = WeightedRandomSampler(1 / np.sqrt(cnt), num_samples=len(tr), replacement=True)   # damp frequent tiles
    dl = DataLoader(TrainDS(imgs, msks, tr, a.crop), batch_size=a.bs, sampler=sampler, drop_last=True,
                    num_workers=a.workers, pin_memory=cuda, persistent_workers=a.workers > 0,
                    worker_init_fn=lambda _: np.random.seed(torch.initial_seed() % 2 ** 32))

    model = build_model(a).to(dev)
    if a.init:
        print("init from", a.init, model.load_state_dict(torch.load(a.init, map_location=dev), strict=False))
    enc = enc_params(model)
    ids = {id(p) for p in enc}
    dec = [p for p in model.parameters() if id(p) not in ids]
    lr = a.lr or (1.5e-4 if a.model == "segformer" else 3e-4)
    opt = torch.optim.AdamW([{"params": enc, "lr": lr * a.enc_mult}, {"params": dec, "lr": lr}], weight_decay=1e-4)
    total = a.epochs * len(dl)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 100) * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * s / total))))
    scaler = torch.amp.GradScaler("cuda", enabled=cuda)
    gt_val = np.asarray(msks[va])

    best, bad, log = -1.0, 0, []
    for ep in range(a.epochs):
        for p in enc:
            p.requires_grad_(ep >= a.freeze_epochs)
        model.train(); ls = []
        for xb, mb in dl:
            xb, mb = xb.to(dev, non_blocking=True), mb.to(dev, non_blocking=True)
            x = make_input(augment_db(xb, a), stats, a.input)
            with torch.autocast(device_type=dev.type, enabled=cuda):
                logit = model(x)
            loss = seg_loss(logit.float(), mb)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            ls.append(loss.item())
        sc = scores(*confusion(predict(model, imgs, va, stats, a.input, dev, tta=False), gt_val, 128))
        log.append(dict(epoch=ep, loss=float(np.mean(ls)), **{f"val_{k}": v for k, v in sc.items()}))
        print(f"ep {ep:02d} loss {np.mean(ls):.4f}  val IoU {sc['iou']:.4f}  F1 {sc['f1']:.4f}", flush=True)
        if sc["iou"] > best:
            best, bad = sc["iou"], 0
            torch.save(model.state_dict(), run / "best.pt")
        else:
            bad += 1
            if bad >= a.patience:
                print("early stop"); break
    pd.DataFrame(log).to_csv(run / "log.csv", index=False)

    model.load_state_dict(torch.load(run / "best.pt", map_location=dev))
    res = {}
    for name, idx in (("val", va), ("test", te)):
        q = predict(model, imgs, idx, stats, a.input, dev, tta=bool(a.tta))
        np.save(run / f"{name}_probs.npy", q); np.save(run / f"{name}_idx.npy", idx)
        res[name] = scores(*confusion(q, np.asarray(msks[idx]), 128))
    (run / "done.json").write_text(json.dumps(dict(best_val_iou=best, at_0p5=res, n_train=len(tr), n_val=len(va), n_test=len(te), env=ENV, args=vars(a)), indent=1, default=str))
    print(f"{run.name} @0.5  val IoU {res['val']['iou']:.4f}  test IoU {res['test']['iou']:.4f}", flush=True)
    del model, opt
    if cuda:
        torch.cuda.empty_cache()


# ----------------------------------------------------------------------------- fusion
def hist(q, g):
    return np.bincount(q[(g == 1)], minlength=256), np.bincount(q[(g == 0)], minlength=256)


def best_t(hp, hn):
    tp = hp[::-1].cumsum()[::-1]; fp = hn[::-1].cumsum()[::-1]; fn = hp.sum() - tp
    iou = tp / (tp + fp + fn + 1e-9)
    t = int(np.argmax(iou[1:])) + 1                      # t=0 would call every pixel oil
    return t, float(iou[t])


def postproc(pred, opening, min_area):
    from scipy import ndimage as ndi
    if opening:
        pred = ndi.binary_opening(pred, structure=np.ones((3, 3)))
    if min_area:
        lab, n = ndi.label(pred)
        if n:
            keep = np.concatenate([[False], ndi.sum(pred, lab, range(1, n + 1)) >= min_area])
            pred = keep[lab]
    return pred


def conf_post(q, g, t, opening, min_area):
    tp, fp, fn = [], [], []
    for qi, gi in zip(q, g):
        p = postproc(qi >= t, opening, min_area); v = gi != 255; pos = gi == 1
        tp.append((p & pos & v).sum()); fp.append((p & ~pos & v).sum()); fn.append((~p & pos & v).sum())
    return np.array(tp), np.array(fp), np.array(fn)


def fuse(a):
    models = a.models.split(",")
    _, msks, meta, _ = load_data(a.data)
    out = Path(a.out)
    runs = {m: out / f"{a.exp}_{m}_{a.input}{a.tag}" for m in models}
    P = {m: {s: np.load(runs[m] / f"{s}_probs.npy") for s in ("val", "test")} for m in models}
    idx = {s: np.load(runs[models[0]] / f"{s}_idx.npy") for s in ("val", "test")}
    G = {s: np.asarray(msks[idx[s]]) for s in idx}
    res = {}
    small = meta.oil_frac.values[idx["test"]] <= 0.30     # tiles with >30% oil dominate pooled pixel scores

    def extras(tp, fp, fn):
        """iou_img: mean of per-tile IoU. iou_le30: pooled IoU without the large-oil tiles."""
        return dict(iou_img=float(np.mean(tp / (tp + fp + fn + 1e-9))),
                    iou_le30=scores(tp[small], fp[small], fn[small])["iou"] if small.any() else float("nan"))

    def evaluate(name, qv, qt):
        t, _ = best_t(*hist(qv, G["val"]))
        c = confusion(qt, G["test"], t)
        res[name] = dict(thr=t / 255, **scores(*c), **extras(*c))

    for m in models:
        evaluate(m, P[m]["val"], P[m]["test"])
    mix = lambda w, s: np.rint(sum(wi * P[m][s].astype(np.float32) for wi, m in zip(w, models))).astype(np.uint8)
    eq = [1 / len(models)] * len(models)
    evaluate("average", mix(eq, "val"), mix(eq, "test"))

    grid = [w for w in itertools.product(range(11), repeat=len(models) - 1) if sum(w) <= 10]
    grid = [[x / 10 for x in (*w, 10 - sum(w))] for w in grid]
    w_best = max(grid, key=lambda w: best_t(*hist(mix(w, "val"), G["val"]))[1])
    qv, qt = mix(w_best, "val"), mix(w_best, "test")
    evaluate("weighted", qv, qt)
    res["weighted"]["weights"] = dict(zip(models, w_best))

    t, _ = best_t(*hist(qv, G["val"]))
    cands = [(o, ma) for o in (0, 1) for ma in (0, 50, 150, 400)]
    o, ma = max(cands, key=lambda c: scores(*conf_post(qv, G["val"], t, *c))["iou"])
    tp, fp, fn = conf_post(qt, G["test"], t, o, ma)
    res["weighted+post"] = dict(thr=t / 255, opening=o, min_area=ma, **scores(tp, fp, fn), **extras(tp, fp, fn))

    blk = meta.block.values[idx["test"]]                  # cluster bootstrap over spatial blocks
    ub, rng = np.unique(blk), np.random.default_rng(0)
    agg = {b: (tp[blk == b].sum(), fp[blk == b].sum(), fn[blk == b].sum()) for b in ub}
    bs = [scores(*np.sum([agg[b] for b in rng.choice(ub, len(ub))], axis=0)) for _ in range(500)]
    for k in ("iou", "f1"):
        res["weighted+post"][f"{k}_ci95"] = [float(np.percentile([x[k] for x in bs], q)) for q in (2.5, 97.5)]

    (out / f"fuse_{a.exp}_{a.input}{a.tag}.json").write_text(json.dumps(res, indent=1))
    print(f"\n{a.exp} {a.input}{a.tag}  (thresholds/weights chosen on the validation fold, scores on the test fold)")
    print(f"{'method':<15}{'IoU':>8}{'F1/Dice':>9}{'Prec':>8}{'Recall':>8}{'IoU/tile':>10}{'IoU<=30%':>10}")
    for k, v in res.items():
        print(f"{k:<15}{v['iou']:>8.4f}{v['f1']:>9.4f}{v['precision']:>8.4f}{v['recall']:>8.4f}"
              f"{v['iou_img']:>10.4f}{v['iou_le30']:>10.4f}")
    print("IoU = pooled over pixels; IoU/tile = mean of per-tile IoU; IoU<=30% = pooled, test tiles with <=30% oil only")
    print("weights", res["weighted"]["weights"], "| post", (o, ma), "| IoU 95% CI", np.round(res["weighted+post"]["iou_ci95"], 4))


def report(a):
    files = sorted(Path(a.out).glob(f"fuse_fold*_{a.input}{a.tag}.json"))
    if not files:
        print("no fused folds yet"); return
    R = [json.loads(f.read_text()) for f in files]
    print(f"{len(R)} folds, {a.input}{a.tag}: mean ± sd across folds (test fold only)")
    ks = ("iou", "f1", "precision", "recall", "iou_img", "iou_le30")
    print(f"{'method':<15}" + "".join(f"{k:>16}" for k in ks))
    for m in R[0]:
        print(f"{m:<15}" + "".join(f"{np.mean([r[m][k] for r in R]):>9.4f}±{np.std([r[m][k] for r in R]):.3f}" for k in ks))
    for e in ("bay", "time"):
        f = Path(a.out) / f"fuse_{e}_{a.input}{a.tag}.json"
        if f.exists():
            r = json.loads(f.read_text())["weighted+post"]
            print(f"{e:<15} weighted+post  IoU {r['iou']:.4f}  F1 {r['f1']:.4f}  P {r['precision']:.4f}  R {r['recall']:.4f}")


# ----------------------------------------------------------------------------- cli
def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--data"); p.add_argument("--out", default="runs")
        p.add_argument("--input", default="vv3", choices=["vv3", "vvvh"])
        p.add_argument("--tag", default="", help="suffix to keep ablations apart, e.g. _scratch")

    def trainargs(p):
        p.add_argument("--encoder", default="resnet34"); p.add_argument("--segformer", default="nvidia/mit-b1")
        p.add_argument("--pretrained", type=int, default=1, help="1 = ImageNet encoder weights, 0 = random init")
        p.add_argument("--init", default=None, help="optional checkpoint (e.g. marine pre-training) to start from")
        p.add_argument("--epochs", type=int, default=25); p.add_argument("--bs", type=int, default=8)
        p.add_argument("--crop", type=int, default=384); p.add_argument("--lr", type=float, default=None)
        p.add_argument("--enc_mult", type=float, default=0.3); p.add_argument("--freeze_epochs", type=int, default=2)
        p.add_argument("--patience", type=int, default=8); p.add_argument("--workers", type=int, default=2)
        p.add_argument("--db_off", type=float, default=1.5); p.add_argument("--speckle", type=float, default=0.3)
        p.add_argument("--tta", type=int, default=1); p.add_argument("--seed", type=int, default=0)
        p.add_argument("--max_train_oil", type=float, default=1.0,
                       help="drop TRAIN tiles whose oil fraction is above this (e.g. 0.5); val/test are untouched")

    t = sub.add_parser("train"); common(t); trainargs(t)
    t.add_argument("--exp", default="fold0"); t.add_argument("--model", required=True, choices=MODELS)
    f = sub.add_parser("fuse"); common(f)
    f.add_argument("--exp", default="fold0"); f.add_argument("--models", default=",".join(MODELS))
    al = sub.add_parser("all"); common(al); trainargs(al)
    al.add_argument("--exps", default="fold0,fold1,fold2,fold3,fold4"); al.add_argument("--models", default=",".join(MODELS))
    r = sub.add_parser("report"); common(r)
    a = ap.parse_args()

    if a.cmd == "train": train(a)
    elif a.cmd == "fuse": fuse(a)
    elif a.cmd == "report": report(a)
    else:
        for e in a.exps.split(","):
            for m in a.models.split(","):
                b = copy.copy(a); b.exp, b.model = e, m
                train(b)
            b = copy.copy(a); b.exp = e
            fuse(b)
        report(a)


if __name__ == "__main__":
    main()
