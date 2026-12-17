"""Encode cubes with the SIREN and save weights, patches and scores. Safe to stop and run again.

Run from the repository root:
    .venv\\Scripts\\python.exe scripts\\encode_siren.py                  all cubes in the master CSV
    .venv\\Scripts\\python.exe scripts\\encode_siren.py --out <folder> --cubes <Cube_ID> ...

Output folder (default results/02_encode_siren/run):
    settings.json          settings of the run; a restart with other settings is refused
    weights/<cube>.bin     FP16 weights, 48,968 bytes
    patches/<cube>.npy     nine decoded patches, float32, shape (9, 32, 32, 150), order as in roi.json
    records/<cube>.json    one row of results, written last: it marks the cube as finished
    encode_runs.csv        all records in one table
    progress.txt           cubes done, last cube, estimated time left
    errors.log             cubes that failed (retried at the next start)

Times are in seconds. train_s is the encoding time (training and probing only).
train_gpu_gb, decode_roi_gpu_gb and decode_patches_gpu_gb are PyTorch peak allocations;
training includes the ROI data, decoding includes only the model and its output.
"""
import argparse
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

from src import siren
from src.loading import DATA, PATCH_SIZE, ROI, ROI_SIZE, ROI_X, ROI_Y, load_cube
from src.scores import patch_mask, psnr, sam, ssim

STEPS = 30_000
DEVICE = "cuda"
N_BANDS = siren.N_BANDS
MAX_FAILURES_IN_A_ROW = 5

SETTINGS = {
    "steps": STEPS, "depth": siren.DEPTH, "width": siren.WIDTH, "lr": siren.LR, "w0": siren.W0,
    "batch": siren.BATCH, "probe_every": siren.PROBE_EVERY, "probe_pixels": siren.PROBE_PIXELS,
    "seed": siren.SEED, "roi": ROI,
}
N_PARAMS = sum(p.numel() for p in siren.Siren().parameters())
WEIGHT_BYTES = 2 * N_PARAMS
N_PATCHES = len(ROI["patch_corners_xy"])
PATCH_SHAPE = (N_PATCHES, PATCH_SIZE, PATCH_SIZE, N_BANDS)


def clock():
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    return time.perf_counter()


def reset_peak():
    if DEVICE == "cuda":
        torch.cuda.reset_peak_memory_stats()


def peak_gb():
    return torch.cuda.max_memory_allocated() / 2**30 if DEVICE == "cuda" else 0.0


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
    weights = out / "weights" / f"{cube_id}.bin"
    patches = out / "patches" / f"{cube_id}.npy"
    return ((out / "records" / f"{cube_id}.json").is_file()
            and weights.is_file() and weights.stat().st_size == WEIGHT_BYTES
            and patches.is_file() and patches.stat().st_size >= 4 * int(np.prod(PATCH_SHAPE)))


def patch_pixels(device):
    """ROI row and column of every patch pixel, patch by patch."""
    offset = torch.arange(PATCH_SIZE, device=device)
    rows, cols = [], []
    for px, py in ROI["patch_corners_xy"]:
        r, c = torch.meshgrid(py - ROI_Y + offset, px - ROI_X + offset, indexing="ij")
        rows.append(r.flatten())
        cols.append(c.flatten())
    return torch.cat(rows), torch.cat(cols)


def score(x, y, mask, patches, prefix):
    out = {}
    for name, m in ((prefix, mask), (prefix + "patch_", patches)):
        out[name + "psnr_db"] = psnr(x, y, m)
        out[name + "ssim"] = ssim(x, y, m)
        out[name + "sam_rad"] = sam(x, y, m)
    return out


def encode_one(row, out):
    cube_id = row.Cube_ID
    t_start = time.perf_counter()

    t0 = time.perf_counter()
    x_np, mask_np, n_filled = load_cube(row)
    load_s = time.perf_counter() - t0

    # train
    x, mask = torch.from_numpy(x_np).to(DEVICE), torch.from_numpy(mask_np).to(DEVICE)
    run = siren.encode(x, mask, STEPS)
    best = run["checkpoints"][STEPS]
    del x, mask

    # save the FP16 weights; everything below uses the reloaded file
    weights = out / "weights" / f"{cube_id}.bin"
    t0 = time.perf_counter()
    write_atomic(weights, lambda p: siren.save_weights(best["state"], p))
    save_s = time.perf_counter() - t0
    fp32_state = best.pop("state")
    model = siren.model_from_state(siren.load_weights(weights), DEVICE)

    # decode the nine patches only
    rows, cols = patch_pixels(DEVICE)
    reset_peak()
    t0 = clock()
    patches = siren.decode(model, rows, cols).reshape(PATCH_SHAPE)
    decode_patches_s = clock() - t0
    decode_patches_gpu_gb = peak_gb()
    patches_np = patches.cpu().numpy()
    del patches

    # decode the whole ROI
    reset_peak()
    t0 = clock()
    y = siren.decode_roi(model)
    decode_roi_s = clock() - t0
    decode_roi_gpu_gb = peak_gb()

    # do the patches from direct decoding match the same places in the full decode?
    patch_max_diff = float((torch.from_numpy(patches_np).to(DEVICE)
                            - y[rows, cols].reshape(PATCH_SHAPE)).abs().max())

    t0 = time.perf_counter()
    x, mask = torch.from_numpy(x_np).to(DEVICE), torch.from_numpy(mask_np).to(DEVICE)
    in_patch = mask & patch_mask(DEVICE)
    results = score(x, y, mask, in_patch, "")
    del y
    y = siren.decode_roi(siren.model_from_state(fp32_state, DEVICE))
    results.update(score(x, y, mask, in_patch, "fp32_"))
    score_s = time.perf_counter() - t0

    write_atomic(out / "patches" / f"{cube_id}.npy", save_npy(patches_np))

    record = {
        "cube": cube_id, "sample_id": int(row.Sample_ID), "stage": row.Stage, "split": row.Split,
        "integration_ms": float(row.Integration_time_ms),
        "filled_pixels": int(n_filled), "invalid_pct": float(100 * (1 - mask_np.mean())),
        "params": N_PARAMS, "weight_bytes": weights.stat().st_size,
        "bpppb": weights.stat().st_size * 8 / (ROI_SIZE * ROI_SIZE * N_BANDS),
        "compression_ratio": ROI_SIZE * ROI_SIZE * N_BANDS * 4 / weights.stat().st_size,
        "steps": STEPS, "seed": siren.SEED, "best_step": best["best_step"],
        "train_s": best["train_s"], "load_s": load_s, "save_s": save_s, "score_s": score_s,
        "decode_roi_s": decode_roi_s, "decode_patches_s": decode_patches_s,
        "train_gpu_gb": run["train_gpu_gb"], "decode_roi_gpu_gb": decode_roi_gpu_gb,
        "decode_patches_gpu_gb": decode_patches_gpu_gb, "patch_max_diff": patch_max_diff,
        **results,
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
        write_atomic(out / "encode_runs.csv", lambda p: pd.DataFrame(records).to_csv(p, index=False))
    except PermissionError:
        print("  note: encode_runs.csv is open in another program; it will be updated later")


def keep_awake():
    """Ask Windows not to sleep while this script runs. Does not block update restarts."""
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(ROOT / "results" / "02_encode_siren" / "run"))
    ap.add_argument("--cubes", nargs="+", help="Cube_IDs to encode (default: all)")
    args = ap.parse_args()

    if DEVICE == "cuda" and not torch.cuda.is_available():
        sys.exit("No GPU found. Use the .venv Python.")

    df = pd.read_csv(DATA / "HSI_DATASET_master.csv")
    order = list(df.Cube_ID)
    wanted = args.cubes or order
    unknown = [c for c in wanted if c not in set(order)]
    if unknown:
        sys.exit(f"Not in the master CSV: {unknown}")

    out = Path(args.out).resolve()
    for sub in ("weights", "patches", "records"):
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

    # short warm-up so GPU start-up cost is not counted in the first cube's time
    blank = torch.zeros(ROI_SIZE, ROI_SIZE, N_BANDS, device=DEVICE)
    siren.encode(blank, torch.ones(ROI_SIZE, ROI_SIZE, dtype=torch.bool, device=DEVICE), siren.PROBE_EVERY)
    del blank

    spent, failed, in_a_row = [], [], 0
    for i, cube_id in enumerate(todo, 1):
        t0 = time.perf_counter()
        try:
            r = encode_one(next(df[df.Cube_ID == cube_id].itertuples()), out)
        except Exception:
            failed.append(cube_id)
            in_a_row += 1
            with open(out / "errors.log", "a", encoding="utf-8") as f:
                f.write(f"--- {datetime.now().isoformat(timespec='seconds')} {cube_id}\n{traceback.format_exc()}\n")
            print(f"[{i}/{len(todo)}] {cube_id} FAILED, see errors.log")
            if in_a_row >= MAX_FAILURES_IN_A_ROW:
                print(f"Stopped after {in_a_row} failures in a row.")
                break
            if DEVICE == "cuda":
                torch.cuda.empty_cache()
            continue
        in_a_row = 0
        spent.append(time.perf_counter() - t0)
        n_done += 1
        left = timedelta(seconds=int(np.mean(spent) * (len(todo) - i)))
        eta = (datetime.now() + left).strftime("%a %H:%M")
        line = (f"[{i}/{len(todo)}] {cube_id}  PSNR {r['psnr_db']:.3f} dB  train {r['train_s']:.0f} s  "
                f"total {spent[-1]:.0f} s  left {left} (ends {eta})")
        print(line, flush=True)
        write_table(out, order)
        try:
            write_text(out / "progress.txt",
                       f"{n_done} of {len(wanted)} finished, {len(failed)} failed\nlast: {line}\n"
                       f"updated: {datetime.now().isoformat(timespec='seconds')}\n")
        except PermissionError:
            pass

    print(f"finished {n_done} of {len(wanted)} | failed this start: {failed or 'none'}")


if __name__ == "__main__":
    main()
