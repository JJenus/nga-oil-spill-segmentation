"""Pull the small result files of a Kaggle notebook run to this machine, repeatably.

  uv run --with kaggle --with pandas python pull_results.py JJenus/nga-run-book            # latest version
  uv run --with kaggle --with pandas python pull_results.py JJenus/nga-run-book --version 3
  python pull_results.py --from-dir ~/Downloads/output     # already downloaded by hand (folder with runs/ inside)

Only done.json, log.csv and fuse_*.json are fetched (a few hundred KB), never the weights (best.pt)
or probability arrays. They are stored under results/pulled/<label>/ and the tidy tables in
results/*.csv are rebuilt from everything stored there plus results/raw_logs/*.txt.

  python pull_results.py JJenus/nga-run-book --version 2 --predictions   # also fetch saved predictions (bigger) for the prediction charts

Needs a Kaggle API token: put kaggle.json in ~/.kaggle/ (Kaggle > Settings > API) or set KAGGLE_API_TOKEN.
"""
import argparse, shutil, subprocess, sys, tempfile
from pathlib import Path

KEEP = r"(done\.json|log\.csv|fuse_.*\.json)$"
HEAVY = r"(done\.json|fuse_.*\.json|test_probs\.npy|test_idx\.npy)$"      # --predictions: adds the saved test predictions (about 30-60 MB per model)
HERE = Path(__file__).resolve().parent


def collect(src, dest, heavy=False):
    """Copy the small files found anywhere under src into dest keeping <run>/<file> layout."""
    n = 0
    for f in Path(src).rglob("*"):
        names = ("done.json", "log.csv") + (("test_probs.npy", "test_idx.npy") if heavy else ())
        if f.is_file() and (f.name in names or (f.name.startswith("fuse_") and f.suffix == ".json")):
            rel = Path(f.parent.name) / f.name if f.name in names else Path(f.name)
            (dest / rel).parent.mkdir(parents=True, exist_ok=True); shutil.copy2(f, dest / rel); n += 1
    return n


def rebuild(results):
    for t in ("runs", "epochs", "fused", "fusion_settings"):
        (results / f"{t}.csv").unlink(missing_ok=True)
    logs = sorted(map(str, (results / "raw_logs").glob("*.txt")))
    if logs:
        subprocess.run([sys.executable, str(HERE / "analysis/parse_logs.py"), *logs], check=True)
    for d in sorted((results / "pulled").glob("*")):
        subprocess.run([sys.executable, str(HERE / "analysis/load_runs.py"), "--runs", str(d), "--into", str(results)], check=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("kernel", nargs="?", help="<owner>/<kernel-slug> of the Kaggle notebook")
    ap.add_argument("--version", help="notebook version number (default: latest)")
    ap.add_argument("--from-dir", help="use a folder you downloaded manually instead of calling Kaggle")
    ap.add_argument("--predictions", action="store_true", help="also fetch test_probs/test_idx (for the prediction charts); stored in results/pulled_heavy/, not in git")
    ap.add_argument("--label", help="name for results/pulled/<label> (default derived from kernel/version)")
    a = ap.parse_args()
    results = HERE / "results"; results.mkdir(exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="kaggle_pull_"))
    if a.from_dir:
        src, label = Path(a.from_dir).expanduser(), a.label or Path(a.from_dir).name
    else:
        if not a.kernel: ap.error("give the kernel, e.g. JJenus/nga-run-book, or --from-dir")
        ref = a.kernel + (f"/{a.version}" if a.version else "")
        r = subprocess.run([sys.executable, "-c", "from kaggle.cli import main; main()", "kernels", "output", ref, "-p", str(tmp), "--file-pattern", HEAVY if a.predictions else KEEP, "-o"])
        if r.returncode: sys.exit("Kaggle download failed (token set? kernel name right? `kaggle kernels list --mine`)")
        src, label = tmp, a.label or (a.kernel.split("/")[-1] + f"_v{a.version or 'latest'}")
    dest = results / ("pulled_heavy" if a.predictions else "pulled") / label
    if dest.exists(): shutil.rmtree(dest)
    n = collect(src, dest, a.predictions)
    if not n: sys.exit(f"no done.json / log.csv / fuse_*.json found in {src}")
    print(f"stored {n} files in {dest}")
    if a.predictions:
        print("prediction files stored; open analysis_notebook.ipynb, the last section draws the prediction charts"); sys.exit(0)
    rebuild(results)
    print("tables rebuilt in results/. Next: open analysis_notebook.ipynb (uv run --with jupyter --with pandas --with matplotlib --with numpy jupyter lab)")
