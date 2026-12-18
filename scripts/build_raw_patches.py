"""Cut the nine 32 x 32 patches of every cube and save them: the raw arm of the classification datasets.
Safe to stop and run again.

Run from the repository root:
    .venv\\Scripts\\python.exe scripts\\build_raw_patches.py                  all cubes in the master CSV
    .venv\\Scripts\\python.exe scripts\\build_raw_patches.py --out <folder> --cubes <Cube_ID> ...

Output folder (default results/03_datasets/raw):
    settings.json          settings of the run; a restart with other settings is refused
    patches/<cube>.npy     nine patches, float32, shape (9, 32, 32, 150), order as in configs/roi.json
    records/<cube>.json    one row of results, written last: it marks the cube as finished
    raw_runs.csv           all records in one table, in master order
    progress.txt           cubes done, last cube, estimated time left
    errors.log             cubes that failed (retried at the next start)

The patches are cut from the output of src.loading.load_cube, the same preprocessed ROI that the SIREN
was trained on: invalid if any band is invalid, clipped to 0 to 1, no rescaling, invalid patch pixels
filled with the median of valid neighbours. Nothing is compressed.

Times are in seconds. load_s is reading the ROI from the cube file, the validity mask, clipping and filling.
cut_s is cutting the nine patches out of the ROI. prep_s is load_s plus cut_s, the time from cube file
to patches in memory. write_s is saving the patch file and is not part of prep_s.
"""
import argparse
import hashlib
import json
import os
import sys
import time
import traceback
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.loading import DATA, PATCH_SIZE, ROI, ROI_SIZE, ROI_X, ROI_Y, load_cube

N_BANDS = 150
N_PATCHES = len(ROI["patch_corners_xy"])
PATCH_SHAPE = (N_PATCHES, PATCH_SIZE, PATCH_SIZE, N_BANDS)
CORNERS = [(px - ROI_X, py - ROI_Y) for px, py in ROI["patch_corners_xy"]]   # column and row of each patch inside the ROI
PATCH_BYTES = 4 * int(np.prod(PATCH_SHAPE))
ROI_BYTES_FP32 = 4 * ROI_SIZE * ROI_SIZE * N_BANDS
MAX_FAILURES_IN_A_ROW = 5

SETTINGS = {
    "dataset": "raw_patches", "dtype": "float32", "patch_shape": list(PATCH_SHAPE),
    "source": "src.loading.load_cube",
    "rule": "invalid if any band invalid, clipped to 0 to 1, no rescaling, invalid patch pixels filled with the median of valid neighbours",
    "roi": ROI,
}


def write_atomic(path, write):
    """Write to a temporary file, then rename, so a half-written file never has the final name."""
    tmp = path.with_name(path.name + ".tmp")
    write(tmp)
    os.replace(tmp, path)


def write_text(path, text):
    write_atomic(path, lambda p: p.write_text(text, encoding="utf-8"))


def save_npy(array):
    def write(path):
        with open(path, "wb") as f:
            np.save(f, array)
    return write


def is_done(out, cube_id):
    patches = out / "patches" / f"{cube_id}.npy"
    return ((out / "records" / f"{cube_id}.json").is_file()
            and patches.is_file() and patches.stat().st_size >= PATCH_BYTES)


def cut_patches(x):
    """The nine patches of a preprocessed ROI x (H, W, 150), shape (9, 32, 32, 150), a copy."""
    return np.stack([x[r:r + PATCH_SIZE, c:c + PATCH_SIZE] for c, r in CORNERS])


def build_one(row, out):
    cube_id = row.Cube_ID
    t_start = time.perf_counter()

    t0 = time.perf_counter()
    x, mask, n_filled = load_cube(row)
    load_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    patches = cut_patches(x)
    cut_s = time.perf_counter() - t0

    assert patches.shape == PATCH_SHAPE and patches.dtype == np.float32, f"{cube_id}: {patches.shape} {patches.dtype}"
    assert np.isfinite(patches).all(), f"{cube_id}: non-finite values in the patches"
    assert patches.min() >= 0.0 and patches.max() <= 1.0, f"{cube_id}: patch values outside 0 to 1"
    assert all(mask[r:r + PATCH_SIZE, c:c + PATCH_SIZE].all() for c, r in CORNERS), f"{cube_id}: invalid pixel left in a patch"

    t0 = time.perf_counter()
    write_atomic(out / "patches" / f"{cube_id}.npy", save_npy(patches))
    write_s = time.perf_counter() - t0

    record = {
        "cube": cube_id, "sample_id": int(row.Sample_ID), "day": int(row.Day), "side": int(row.Side),
        "stage": row.Stage, "label": int(row.Label_6Class), "split": row.Split,
        "integration_ms": float(row.Integration_time_ms),
        "filled_pixels": int(n_filled), "invalid_pct": float(100 * (1 - mask.mean())),
        "patch_bytes": PATCH_BYTES, "roi_bytes_fp32": ROI_BYTES_FP32, "cube_file_bytes": int(row.Raw_bytes),
        "patch_min": float(patches.min()), "patch_max": float(patches.max()),
        "patch_sha256": hashlib.sha256(patches.tobytes()).hexdigest(),
        "load_s": load_s, "cut_s": cut_s, "prep_s": load_s + cut_s, "write_s": write_s,
        "total_s": time.perf_counter() - t_start,
        "finished": datetime.now().isoformat(timespec="seconds"),
    }
    write_text(out / "records" / f"{cube_id}.json", json.dumps(record, indent=1))
    return record


def write_table(out, order):
    records = [json.loads(p.read_text(encoding="utf-8")) for c in order
               if (p := out / "records" / f"{c}.json").is_file()]
    if not records:
        return
    try:
        write_atomic(out / "raw_runs.csv", lambda p: pd.DataFrame(records).to_csv(p, index=False))
    except PermissionError:
        print("  note: raw_runs.csv is open in another program; it will be updated later")


def keep_awake():
    """Ask Windows not to sleep while this script runs. Does not block update restarts."""
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(ROOT / "results" / "03_datasets" / "raw"))
    ap.add_argument("--cubes", nargs="+", help="Cube_IDs to process (default: all)")
    args = ap.parse_args()

    df = pd.read_csv(DATA / "HSI_DATASET_master.csv")
    order = list(df.Cube_ID)
    wanted = args.cubes or order
    unknown = [c for c in wanted if c not in set(order)]
    if unknown:
        sys.exit(f"Not in the master CSV: {unknown}")

    out = Path(args.out).resolve()
    for sub in ("patches", "records"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    settings_file = out / "settings.json"
    if settings_file.is_file():
        saved = json.loads(settings_file.read_text(encoding="utf-8"))
        if saved != SETTINGS:
            sys.exit(f"Settings differ from those in {settings_file}. Use another --out folder.")
    else:
        write_text(settings_file, json.dumps(SETTINGS, indent=1))

    todo = [c for c in wanted if not is_done(out, c)]
    n_done = len(wanted) - len(todo)
    print(f"{len(wanted)} cubes | {n_done} already finished | {len(todo)} to do | output: {out}")
    if not todo:
        write_table(out, order)
        return
    keep_awake()

    spent, failed, in_a_row = [], [], 0
    for i, cube_id in enumerate(todo, 1):
        t0 = time.perf_counter()
        try:
            r = build_one(next(df[df.Cube_ID == cube_id].itertuples()), out)
        except Exception:
            failed.append(cube_id)
            in_a_row += 1
            with open(out / "errors.log", "a", encoding="utf-8") as f:
                f.write(f"--- {datetime.now().isoformat(timespec='seconds')} {cube_id}\n{traceback.format_exc()}\n")
            print(f"[{i}/{len(todo)}] {cube_id} FAILED, see errors.log")
            if in_a_row >= MAX_FAILURES_IN_A_ROW:
                print(f"Stopped after {in_a_row} failures in a row.")
                break
            continue
        in_a_row = 0
        spent.append(time.perf_counter() - t0)
        n_done += 1
        left = timedelta(seconds=int(np.mean(spent) * (len(todo) - i)))
        eta = (datetime.now() + left).strftime("%a %H:%M")
        line = (f"[{i}/{len(todo)}] {cube_id}  prep {r['prep_s']:.1f} s  filled {r['filled_pixels']}  "
                f"total {spent[-1]:.1f} s  left {left} (ends {eta})")
        print(line, flush=True)
        write_table(out, order)
        try:
            write_text(out / "progress.txt",
                       f"{n_done} of {len(wanted)} finished, {len(failed)} failed\nlast: {line}\n"
                       f"updated: {datetime.now().isoformat(timespec='seconds')}\n")
        except PermissionError:
            pass

    write_table(out, order)
    print(f"finished {n_done} of {len(wanted)} | failed this start: {failed or 'none'}")


if __name__ == "__main__":
    main()
