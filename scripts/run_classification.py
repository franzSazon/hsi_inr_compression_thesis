"""Runs scripts/train_classifier.py for every dataset and seed, one after another.

Started by notebooks/04b_classify.ipynb as a separate process, so it keeps going if the notebook kernel stops.
Usage: python -u scripts/run_classification.py --data-root results/03_datasets --out-root results/04_classify \
           --datasets raw siren jpeg_q17 pca --seeds 0 1 2 3 4 5 6 7 8 9 --variant std
Any other option is passed on to train_classifier.py.

Finished runs are skipped by looking for result.json. An unfinished run continues from its last checkpoint.
If a run fails, the reason goes to errors.log in the output folder and the script stops. If Python crashes while closing,
after result.json was written, the run counts as finished and a line that starts with NOTE is added to the log.
The lines that start with === are read by the live monitor in the notebook. Do not change their form.
"""
import argparse
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def say(text):
    print(text, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", required=True, type=Path)
    ap.add_argument("--out-root", required=True, type=Path)
    ap.add_argument("--datasets", required=True, nargs="+")
    ap.add_argument("--seeds", required=True, nargs="+", type=int)
    ap.add_argument("--variant", required=True)
    args, extra = ap.parse_known_args()

    args.out_root.mkdir(parents=True, exist_ok=True)
    errors = args.out_root / "errors.log"
    errors.unlink(missing_ok=True)                      # console.log keeps the history of earlier starts
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    todo = [(d, s) for d in args.datasets for s in args.seeds
            if not (args.out_root / d / f"{args.variant}_seed{s}" / "result.json").is_file()]
    say(f"{len(todo)} of {len(args.datasets) * len(args.seeds)} runs to do")
    for dataset, seed in todo:
        say(f"=== start {dataset} {seed} {datetime.now().isoformat(timespec='seconds')}")
        t0 = time.time()
        code = subprocess.run([sys.executable, "-u", str(ROOT / "scripts" / "train_classifier.py"),
                               "--dataset", dataset, "--data-root", str(args.data_root), "--out-root", str(args.out_root),
                               "--seed", str(seed), "--variant", args.variant, *extra],
                              cwd=ROOT, stderr=subprocess.STDOUT, creationflags=flags).returncode
        finished = (args.out_root / dataset / f"{args.variant}_seed{seed}" / "result.json").is_file()
        if code != 0 and finished:
            # result.json is written last, so all scores and files of this run were saved before Python crashed on closing
            say(f"NOTE {dataset} seed {seed}: Python closed with code {code} after the run had saved its results")
        elif code != 0:
            errors.write_text(f"{datetime.now().isoformat(timespec='seconds')} {dataset} seed {seed} stopped with code {code}. "
                              "The reason is at the end of console.log.\n")
            say(f"=== failed {dataset} {seed} {code}")
            sys.exit(1)
        say(f"=== done {dataset} {seed} {time.time() - t0:.1f}")
    say("=== all done")


if __name__ == "__main__":
    main()
