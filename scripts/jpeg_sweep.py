"""Quality sweep of the JPEG arm on the 24 SIREN search cubes, and the choice of the two operating points.
Safe to stop and run again. Writes scores and sizes only, no patches.

Run from the repository root, first the coarse stage, then the refine stage:
    .venv\\Scripts\\python.exe scripts\\jpeg_sweep.py --stage coarse
    .venv\\Scripts\\python.exe scripts\\jpeg_sweep.py --stage refine
Options for a trial: --out <folder> --cubes <Cube_ID> ... --grid <q> ... --target-db <dB>

Output folder (default results/03_datasets/jpeg_sweep):
    settings.json          settings of the sweep; a restart with other settings or other library versions is refused
    records/<cube>__q<qq>.json   one row per cube and quality, written last: it marks that pair as finished
    jpeg_sweep.csv         all records in one table
    operating_points.json  written at the end of the refine stage: the rule, the means and the two chosen qualities
    progress.txt, errors.log

Rule for the operating points, fixed before any sweep result was read:
    The coarse grid is 1, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 95. Every grid quality is coded for every cube.
    Mean ROI PSNR is the mean over the cubes of the PSNR on the valid pixels. Mean PSNR must not fall and mean bytes
    must rise strictly along the grid, else the refine stage stops and the sweep is looked at first.
    The target is the mean ROI PSNR of the SIREN with FP16 weights over all 512 cubes, from
    results/02_encode_siren/encode_runs.csv.
    Point A is the lowest quality in the grid.
    The bracket is the first pair of neighbouring grid qualities whose mean PSNR is below or at, and at or above,
    the target. The refine stage codes every integer quality strictly between them.
    Point B is the quality among the two bracket ends and the integers between them whose mean PSNR is closest to
    the target, the lower quality if two are equally close.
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
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import jpeg_codec
from src.loading import DATA, ROI, ROI_SIZE, load_cube
from src.run_io import write_atomic, write_text
from src.scores import patch_mask, psnr, sam, ssim

GRID = [1, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 95]
SEARCH_FILE = ROOT / "results" / "01_siren_search" / "search_cubes.csv"
SIREN_FILE = ROOT / "results" / "02_encode_siren" / "encode_runs.csv"
MAX_FAILURES_IN_A_ROW = 5
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RULE = ("Point A is the lowest grid quality. Point B is the quality among the two grid qualities that bracket the "
        "target mean ROI PSNR and the integers between them whose mean PSNR is closest to the target, the lower "
        "quality if two are equally close. The target is the SIREN FP16 mean ROI PSNR over all 512 cubes.")


def make_settings(cubes, grid):
    return {
        "arm": "jpeg_sweep", "grid": grid, "cubes": len(cubes),
        "cubes_sha256": hashlib.sha256(",".join(cubes).encode()).hexdigest(),
        "codec": jpeg_codec.SETTINGS, "libraries": jpeg_codec.library_versions(),
        "fill": "none, invalid pixels stay zero as loaded and are not scored",
        "source": "src.loading.load_cube", "roi": ROI,
    }


def sync():
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()


def clock():
    sync()
    return time.perf_counter()


def reset_peak():
    if DEVICE.type == "cuda":
        torch.cuda.reset_peak_memory_stats()


def peak_gb():
    return torch.cuda.max_memory_allocated() / 2**30 if DEVICE.type == "cuda" else float("nan")


def record_file(out, cube_id, quality):
    return out / "records" / f"{cube_id}__q{quality:02d}.json"


def is_done(out, cube_id, quality):
    f = record_file(out, cube_id, quality)
    return f.is_file() and json.loads(f.read_text(encoding="utf-8")).get("quality") == quality


def score(x, y, mask, in_patch):
    out = {}
    for prefix, m in (("", mask), ("patch_", in_patch)):
        out[prefix + "psnr_db"] = psnr(x, y, m)
        out[prefix + "ssim"] = ssim(x, y, m)
        out[prefix + "sam_rad"] = sam(x, y, m)
    return out


def sweep_cube(row, out, qualities):
    """Load the cube once and code it at every quality in the list. Returns the records."""
    cube_id = row.Cube_ID
    t0 = time.perf_counter()
    x_np, mask_np, n_filled = load_cube(row)
    load_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    u8 = jpeg_codec.to_bands_u8(x_np)
    prep8_s = time.perf_counter() - t0

    x, mask = torch.from_numpy(x_np).to(DEVICE), torch.from_numpy(mask_np).to(DEVICE)
    in_patch = mask & patch_mask(DEVICE)
    records = []
    for q in qualities:
        streams, encode_s = jpeg_codec.encode_bands(u8, q)
        y_np, decode_s = jpeg_codec.decode_bands(streams, ROI_SIZE, ROI_SIZE)
        size = jpeg_codec.size_fields(streams, ROI_SIZE, ROI_SIZE)
        stream_sha256 = jpeg_codec.streams_sha256(streams)
        del streams

        reset_peak()
        t0 = clock()
        y = torch.from_numpy(y_np).to(DEVICE)
        upload_s = clock() - t0
        del y_np
        t0 = clock()
        results = score(x, y, mask, in_patch)
        score_s = clock() - t0
        gpu_peak_gb = peak_gb()
        del y

        record = {
            "cube": cube_id, "sample_id": int(row.Sample_ID), "stage": row.Stage, "split": row.Split,
            "filled_pixels": int(n_filled), "invalid_pct": float(100 * (1 - mask_np.mean())),
            "quality": q, **size, "stream_sha256": stream_sha256, **results,
            "load_s_shared": load_s, "prep8_s": prep8_s, "encode_s": encode_s, "decode_s": decode_s,
            "upload_s": upload_s, "score_s": score_s, "gpu_peak_gb": gpu_peak_gb,
            "finished": datetime.now().isoformat(timespec="seconds"),
        }
        write_text(record_file(out, cube_id, q), json.dumps(record, indent=1))
        records.append(record)
    return records


def read_records(out, cubes, qualities):
    """All records of the given cubes and qualities. Exits if one is missing."""
    rows, missing = [], []
    for c in cubes:
        for q in qualities:
            f = record_file(out, c, q)
            if f.is_file():
                rows.append(json.loads(f.read_text(encoding="utf-8")))
            else:
                missing.append((c, q))
    if missing:
        sys.exit(f"{len(missing)} cube and quality pairs are not finished yet, first {missing[:3]}. Run the earlier stage again.")
    return pd.DataFrame(rows)


def means_by_quality(out, cubes, qualities):
    d = read_records(out, cubes, qualities)
    return d.groupby("quality")[["psnr_db", "ssim", "sam_rad", "patch_psnr_db", "total_bytes", "bpppb"]].mean().sort_index()


def monotonic_problems(means):
    problems = []
    q, p, b = list(means.index), means.psnr_db.values, means.total_bytes.values
    for i in range(1, len(q)):
        if p[i] < p[i - 1]:
            problems.append(f"mean PSNR falls from quality {q[i - 1]} to {q[i]}: {p[i - 1]:.3f} to {p[i]:.3f} dB")
        if b[i] <= b[i - 1]:
            problems.append(f"mean bytes do not rise from quality {q[i - 1]} to {q[i]}: {b[i - 1]:.0f} to {b[i]:.0f}")
    return problems


def find_bracket(psnr_by_q, target):
    q = list(psnr_by_q.index)
    for lo, hi in zip(q[:-1], q[1:]):
        if psnr_by_q[lo] <= target <= psnr_by_q[hi]:
            return lo, hi
    sys.exit(f"The target {target:.3f} dB is not inside the mean PSNR range {psnr_by_q.min():.3f} to "
             f"{psnr_by_q.max():.3f} dB of the grid. Nothing was chosen.")


def siren_target(cubes):
    d = pd.read_csv(SIREN_FILE)
    on_sweep = d[d.cube.isin(cubes)].psnr_db
    return float(d.psnr_db.mean()), (float(on_sweep.mean()) if len(on_sweep) == len(cubes) else None), len(d)


def choose(out, cubes, grid, target, target_source, siren_on_sweep, n_siren):
    means = means_by_quality(out, cubes, grid)
    problems = monotonic_problems(means)
    if problems:
        sys.exit("The coarse sweep fails the monotonic check, nothing was chosen:\n  " + "\n  ".join(problems))
    lo, hi = find_bracket(means.psnr_db, target)
    refined = list(range(lo + 1, hi))
    cand = [lo, hi] + refined
    allq = sorted(set(grid) | set(refined))
    full = means_by_quality(out, cubes, allq)
    best = min(cand, key=lambda q: (abs(full.psnr_db[q] - target), q))
    info = {
        "rule": RULE, "target_db": target, "target_source": target_source, "siren_cubes_in_target": n_siren,
        "siren_mean_psnr_db_on_sweep_cubes": siren_on_sweep,
        "grid": grid, "sweep_cubes": len(cubes), "bracket": [lo, hi], "refined_qualities": refined,
        "point_a": min(grid), "point_b": best,
        "point_b_mean_psnr_db": float(full.psnr_db[best]), "point_b_gap_db": float(full.psnr_db[best] - target),
        "mean_by_quality": {str(q): {k: float(v) for k, v in full.loc[q].items()} for q in full.index},
        "chosen": datetime.now().isoformat(timespec="seconds"),
    }
    write_text(out / "operating_points.json", json.dumps(info, indent=1))
    return info


def write_table(out, cubes, qualities):
    rows = []
    for c in cubes:
        for q in qualities:
            f = record_file(out, c, q)
            if f.is_file():
                rows.append(json.loads(f.read_text(encoding="utf-8")))
    if rows:
        try:
            write_atomic(out / "jpeg_sweep.csv", lambda p: pd.DataFrame(rows).drop(columns="band_bytes").to_csv(p, index=False))
        except PermissionError:
            print("  note: jpeg_sweep.csv is open in another program; it will be updated later")


def keep_awake():
    """Ask Windows not to sleep while this script runs. Does not block update restarts."""
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--stage", choices=("coarse", "refine"), required=True)
    ap.add_argument("--out", default=str(ROOT / "results" / "03_datasets" / "jpeg_sweep"))
    ap.add_argument("--cubes", nargs="+", help="Cube_IDs (default: the 24 SIREN search cubes), for a trial")
    ap.add_argument("--grid", nargs="+", type=int, help="grid of qualities (default: the grid in the rule), for a trial")
    ap.add_argument("--target-db", type=float, help="target PSNR for the refine stage, for a trial")
    args = ap.parse_args()

    df = pd.read_csv(DATA / "HSI_DATASET_master.csv")
    rows = {r.Cube_ID: r for r in df.itertuples()}
    search = list(pd.read_csv(SEARCH_FILE).Cube_ID)
    cubes_wanted = args.cubes or search
    unknown = [c for c in cubes_wanted if c not in rows]
    if unknown:
        sys.exit(f"Not in the master CSV: {unknown}")
    cubes = [c for c in df.Cube_ID if c in set(cubes_wanted)]                 # master order
    grid = sorted(set(args.grid)) if args.grid else GRID
    if any(not 1 <= q <= 100 for q in grid):
        sys.exit("qualities must be from 1 to 100")

    out = Path(args.out).resolve()
    (out / "records").mkdir(parents=True, exist_ok=True)
    settings, settings_file = make_settings(cubes, grid), out / "settings.json"
    if settings_file.is_file():
        if json.loads(settings_file.read_text(encoding="utf-8")) != settings:
            sys.exit(f"Settings or library versions differ from those in {settings_file}. Use another --out folder.")
    else:
        write_text(settings_file, json.dumps(settings, indent=1))
    keep_awake()

    if args.stage == "coarse":
        qualities, target = grid, None
    else:
        means = means_by_quality(out, cubes, grid)
        problems = monotonic_problems(means)
        if problems:
            sys.exit("The coarse sweep fails the monotonic check, look at it first:\n  " + "\n  ".join(problems))
        if args.target_db is not None:
            target, target_source, siren_on_sweep, n_siren = args.target_db, "command line", None, 0
        else:
            target, siren_on_sweep, n_siren = siren_target(cubes)
            target_source = f"mean of psnr_db over {n_siren} cubes in {SIREN_FILE.relative_to(ROOT)}"
        lo, hi = find_bracket(means.psnr_db, target)
        qualities = list(range(lo + 1, hi))
        print(f"target {target:.4f} dB | bracket {lo} to {hi} | integer qualities to code: {qualities or 'none'}")

    pairs_todo = {c: [q for q in qualities if not is_done(out, c, q)] for c in cubes}
    cubes_todo = [c for c in cubes if pairs_todo[c]]
    n_pairs = sum(len(v) for v in pairs_todo.values())
    print(f"stage {args.stage} | {len(cubes)} cubes | qualities {qualities} | {n_pairs} cube and quality pairs to do | "
          f"device {DEVICE} | {jpeg_codec.library_versions()} | output: {out}")

    spent, failed, in_a_row = [], [], 0
    for i, cube_id in enumerate(cubes_todo, 1):
        t0 = time.perf_counter()
        try:
            recs = sweep_cube(rows[cube_id], out, pairs_todo[cube_id])
        except Exception:
            failed.append(cube_id)
            in_a_row += 1
            with open(out / "errors.log", "a", encoding="utf-8") as f:
                f.write(f"--- {datetime.now().isoformat(timespec='seconds')} {cube_id}\n{traceback.format_exc()}\n")
            print(f"[{i}/{len(cubes_todo)}] {cube_id} FAILED, see errors.log")
            if in_a_row >= MAX_FAILURES_IN_A_ROW:
                print(f"Stopped after {in_a_row} failures in a row.")
                break
            continue
        in_a_row = 0
        spent.append(time.perf_counter() - t0)
        left = timedelta(seconds=int(np.mean(spent) * (len(cubes_todo) - i)))
        eta = (datetime.now() + left).strftime("%a %H:%M")
        line = (f"[{i}/{len(cubes_todo)}] {cube_id}  {len(recs)} qualities  total {spent[-1]:.1f} s  "
                f"left {left} (ends {eta})")
        print(line, flush=True)
        write_table(out, cubes, sorted(set(grid) | set(qualities)))
        try:
            write_text(out / "progress.txt", f"{i} of {len(cubes_todo)} cubes of this start finished, {len(failed)} failed\n"
                       f"last: {line}\nupdated: {datetime.now().isoformat(timespec='seconds')}\n")
        except PermissionError:
            pass

    write_table(out, cubes, sorted(set(grid) | set(qualities)))
    if failed:
        print(f"failed this start: {failed}. The stage is not complete.")
        return
    if args.stage == "refine":
        info = choose(out, cubes, grid, target, target_source, siren_on_sweep, n_siren)
        print(f"operating points written: A = quality {info['point_a']}, B = quality {info['point_b']} "
              f"with mean ROI PSNR {info['point_b_mean_psnr_db']:.3f} dB, {info['point_b_gap_db']:+.3f} dB from the target")
    else:
        print("coarse stage finished. Read the table in the notebook, then run the refine stage.")


if __name__ == "__main__":
    main()
