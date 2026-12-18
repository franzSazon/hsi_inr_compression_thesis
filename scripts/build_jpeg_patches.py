"""JPEG arm of the classification datasets: code every cube at one JPEG quality, decode it, and save the nine
patches of the decoded ROI. Safe to stop and run again.

Run from the repository root, once for each quality:
    .venv\\Scripts\\python.exe scripts\\build_jpeg_patches.py --quality 1
    .venv\\Scripts\\python.exe scripts\\build_jpeg_patches.py --quality 17 --out <folder> --cubes <Cube_ID> ...

Output folder (default results/03_datasets/jpeg_q<quality, two digits>):
    settings.json          settings of the run; a restart with other settings or other library versions is refused
    patches/<cube>.npy     nine patches of the decoded ROI, float32, shape (9, 32, 32, 150), order as in configs/roi.json
    records/<cube>.json    one row of results, written last: it marks the cube as finished
    jpeg_runs.csv          all records in one table, in master order
    progress.txt           cubes done, last cube, estimated time left
    errors.log             cubes that failed (retried at the next start)

Each cube is loaded with src.loading.load_cube, so the invalid pixels are zeros and nothing is filled. Every band
of the ROI is rounded to 8 bit and coded as its own grayscale baseline JPEG at the given quality, see
src/jpeg_codec.py. The 150 files are decoded again, the whole ROI is scored against the loaded ROI on the
valid pixels, and the nine patches are cut from the decoded ROI. The encoded bytes are not kept: the record
holds the size of every band, their total and a SHA-256 of the byte strings.

Scores are PSNR with data range 1, SSIM per band and SAM in radians, from src.scores, for the ROI and for the
nine patches, as for the SIREN and PCA arms. Times are in seconds. load_s is reading and preprocessing,
prep8_s is rounding to 8 bit, encode_s and decode_s are the JPEG coding and decoding, cut_s is cutting the
patches, upload_s is copying the ROI and the decoded ROI to the GPU, score_s is the scoring, write_s is saving
the patch file. gpu_peak_gb is the PyTorch peak allocation over the cube.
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
from src.loading import DATA, PATCH_SIZE, ROI, ROI_SIZE, ROI_X, ROI_Y, load_cube
from src.run_io import cut_patches, save_npy, write_atomic, write_text
from src.scores import patch_mask, psnr, sam, ssim

N_BANDS = 150
N_PATCHES = len(ROI["patch_corners_xy"])
CORNERS = [(px - ROI_X, py - ROI_Y) for px, py in ROI["patch_corners_xy"]]   # column and row of each patch inside the ROI
MAX_FAILURES_IN_A_ROW = 5
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_settings(quality):
    return {
        "arm": "jpeg", "quality": quality, "patches_dtype": "float32",
        "codec": jpeg_codec.SETTINGS, "libraries": jpeg_codec.library_versions(),
        "fill": "none, invalid pixels stay zero as loaded and are not scored",
        "decoded": "the whole ROI is decoded, then the nine patches are cut from it",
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


def is_done(out, cube_id, quality):
    patches = out / "patches" / f"{cube_id}.npy"
    record = out / "records" / f"{cube_id}.json"
    if not (record.is_file() and patches.is_file()):
        return False
    return (patches.stat().st_size >= 4 * N_PATCHES * PATCH_SIZE * PATCH_SIZE * N_BANDS
            and json.loads(record.read_text(encoding="utf-8")).get("quality") == quality)


def score(x, y, mask, in_patch):
    out = {}
    for prefix, m in (("", mask), ("patch_", in_patch)):
        out[prefix + "psnr_db"] = psnr(x, y, m)
        out[prefix + "ssim"] = ssim(x, y, m)
        out[prefix + "sam_rad"] = sam(x, y, m)
    return out


def build_one(row, out, quality):
    cube_id = row.Cube_ID
    t_start = time.perf_counter()

    t0 = time.perf_counter()
    x_np, mask_np, n_filled = load_cube(row)
    load_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    u8 = jpeg_codec.to_bands_u8(x_np)
    prep8_s = time.perf_counter() - t0
    streams, encode_s = jpeg_codec.encode_bands(u8, quality)
    del u8
    y_np, decode_s = jpeg_codec.decode_bands(streams, ROI_SIZE, ROI_SIZE)
    size = jpeg_codec.size_fields(streams, ROI_SIZE, ROI_SIZE)
    stream_sha256 = jpeg_codec.streams_sha256(streams)
    del streams

    t0 = time.perf_counter()
    patches = cut_patches(y_np, CORNERS, PATCH_SIZE)
    cut_s = time.perf_counter() - t0
    shape = (N_PATCHES, PATCH_SIZE, PATCH_SIZE, N_BANDS)
    assert patches.shape == shape and patches.dtype == np.float32, f"{cube_id}: {patches.shape} {patches.dtype}"
    assert np.isfinite(patches).all(), f"{cube_id}: non-finite values in the patches"
    assert patches.min() >= 0.0 and patches.max() <= 1.0, f"{cube_id}: patch values outside 0 to 1"
    assert all(mask_np[r:r + PATCH_SIZE, c:c + PATCH_SIZE].all() for c, r in CORNERS), f"{cube_id}: invalid pixel left in a patch"

    reset_peak()
    t0 = clock()
    x, y = torch.from_numpy(x_np).to(DEVICE), torch.from_numpy(y_np).to(DEVICE)
    mask = torch.from_numpy(mask_np).to(DEVICE)
    upload_s = clock() - t0
    del y_np

    t0 = clock()
    results = score(x, y, mask, mask & patch_mask(DEVICE))
    score_s = clock() - t0
    gpu_peak_gb = peak_gb()
    del x, y

    t0 = time.perf_counter()
    write_atomic(out / "patches" / f"{cube_id}.npy", save_npy(patches))
    write_s = time.perf_counter() - t0

    record = {
        "cube": cube_id, "sample_id": int(row.Sample_ID), "day": int(row.Day), "side": int(row.Side),
        "stage": row.Stage, "label": int(row.Label_6Class), "split": row.Split,
        "integration_ms": float(row.Integration_time_ms),
        "filled_pixels": int(n_filled), "invalid_pct": float(100 * (1 - mask_np.mean())),
        "quality": quality, **size, "stream_sha256": stream_sha256,
        "patch_bytes": int(patches.nbytes),
        "patch_min": float(patches.min()), "patch_max": float(patches.max()),
        "patch_sha256": hashlib.sha256(patches.tobytes()).hexdigest(),
        **results,
        "load_s": load_s, "prep8_s": prep8_s, "encode_s": encode_s, "decode_s": decode_s, "cut_s": cut_s,
        "upload_s": upload_s, "score_s": score_s, "write_s": write_s, "gpu_peak_gb": gpu_peak_gb,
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
        write_atomic(out / "jpeg_runs.csv", lambda p: pd.DataFrame(records).to_csv(p, index=False))
    except PermissionError:
        print("  note: jpeg_runs.csv is open in another program; it will be updated later")


def keep_awake():
    """Ask Windows not to sleep while this script runs. Does not block update restarts."""
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--quality", type=int, required=True, help="JPEG quality, 1 to 100")
    ap.add_argument("--out", help="default results/03_datasets/jpeg_q<quality>")
    ap.add_argument("--cubes", nargs="+", help="Cube_IDs to code (default: all)")
    args = ap.parse_args()
    if not 1 <= args.quality <= 100:
        sys.exit("--quality must be from 1 to 100")

    df = pd.read_csv(DATA / "HSI_DATASET_master.csv")
    order = list(df.Cube_ID)
    rows = {r.Cube_ID: r for r in df.itertuples()}
    wanted = args.cubes or order
    unknown = [c for c in wanted if c not in rows]
    if unknown:
        sys.exit(f"Not in the master CSV: {unknown}")

    out = Path(args.out).resolve() if args.out else ROOT / "results" / "03_datasets" / f"jpeg_q{args.quality:02d}"
    for sub in ("patches", "records"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    settings, settings_file = make_settings(args.quality), out / "settings.json"
    if settings_file.is_file():
        if json.loads(settings_file.read_text(encoding="utf-8")) != settings:
            sys.exit(f"Settings or library versions differ from those in {settings_file}. Use another --out folder.")
    else:
        write_text(settings_file, json.dumps(settings, indent=1))
    keep_awake()

    todo = [c for c in wanted if not is_done(out, c, args.quality)]
    n_done = len(wanted) - len(todo)
    print(f"quality {args.quality} | {len(wanted)} cubes | {n_done} already finished | {len(todo)} to do | "
          f"device {DEVICE} | {jpeg_codec.library_versions()} | output: {out}")
    if not todo:
        write_table(out, order)
        return

    spent, failed, in_a_row = [], [], 0
    for i, cube_id in enumerate(todo, 1):
        t0 = time.perf_counter()
        try:
            r = build_one(rows[cube_id], out, args.quality)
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
        line = (f"[{i}/{len(todo)}] {cube_id}  psnr {r['psnr_db']:.2f} dB  {r['total_bytes']} bytes  "
                f"encode {r['encode_s']:.2f} s  total {spent[-1]:.1f} s  left {left} (ends {eta})")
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
