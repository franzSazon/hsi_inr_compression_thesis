"""Fit one PCA on the training cubes, project every cube, and save the nine patches of scores: the PCA arm of the
classification datasets. Safe to stop and run again.

Run from the repository root:
    .venv\\Scripts\\python.exe scripts\\build_pca_patches.py                  all cubes in the master CSV
    .venv\\Scripts\\python.exe scripts\\build_pca_patches.py --out <folder> --cubes <Cube_ID> ... --fit-limit <n>

Output folder (default results/03_datasets/pca):
    settings.json          settings of the run; a restart with other settings is refused
    fit_state.npz          running sums of the fit, saved every 20 cubes so that a stopped fit can go on
    pca_basis.npz          mean, all 150 components and eigenvalues, and k
    pca_fit.json           the fit in readable form: k, variance table, pixels, times
    fit_progress.txt       progress of the fit
    patches/<cube>.npy     nine patches of scores, float32, shape (9, 32, 32, k), order as in configs/roi.json
    records/<cube>.json    one row of results, written last: it marks the cube as finished
    pca_runs.csv           all records in one table, in master order
    progress.txt           cubes done, last cube, estimated time left
    errors.log             cubes that failed (retried at the next start)

The PCA is fitted once, on the valid pixels of the whole ROI of every training cube, as loaded by
src.loading.load_cube. Mean-centred only: no z-score, no rescaling. k is the smallest number of components
whose cumulative variance reaches 99 percent on that fit. Validation and test cubes are projected with the
training basis. Nothing from them enters the fit.

Each cube is then loaded again, its whole ROI projected to k scores per pixel, and the nine patches cut from
the scores. The ROI is also reconstructed from the scores, clipped to 0 to 1, and scored on the valid pixels
in the same way as the SIREN: PSNR with data range 1, SSIM per band, SAM in radians, for the ROI and for the
nine patches. The scores of the whole ROI are not saved, only the nine patches.

Times are in seconds. In the fit, load_s is reading the training cubes, acc_s is the sums, eig_s is the
eigendecomposition. Per cube, load_s is reading and preprocessing, project_s is turning the ROI into scores
and is the PCA encoding of one cube, cut_s is cutting the nine patches and copying them to the CPU, recon_s is
reconstructing the ROI from the scores and clipping, and is the PCA decoding, score_s is the scoring, write_s
is saving the patch file. gpu_peak_gb is the PyTorch peak allocation over the cube.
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

from src.loading import DATA, PATCH_SIZE, ROI, ROI_SIZE, ROI_X, ROI_Y, load_cube
from src.scores import patch_mask, psnr, sam, ssim

N_BANDS = 150
N_PATCHES = len(ROI["patch_corners_xy"])
CORNERS = [(px - ROI_X, py - ROI_Y) for px, py in ROI["patch_corners_xy"]]   # column and row of each patch inside the ROI
ROI_BYTES_FP32 = 4 * ROI_SIZE * ROI_SIZE * N_BANDS
VARIANCE = 0.99
CHECKPOINT = 20                      # cubes between saves of the fit state
CHUNK = 1 << 17                      # pixels at a time in the sums
MAX_FAILURES_IN_A_ROW = 5
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_settings(fit_cubes):
    return {
        "arm": "pca", "scores_dtype": "float32",
        "fit": "one global PCA on the valid ROI pixels of the training cubes, validation and test projected with it",
        "fit_cubes": len(fit_cubes), "fit_cubes_sha256": hashlib.sha256(",".join(fit_cubes).encode()).hexdigest(),
        "scaling": "mean-centred only, no z-score, no rescaling",
        "variance_target": VARIANCE, "k_rule": "smallest k with cumulative variance >= target on the fit",
        "reconstruction": "mean + scores @ components, clipped to 0 to 1, scored on valid pixels like the SIREN",
        "source": "src.loading.load_cube", "roi": ROI,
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


def save_npz(**arrays):
    def write(path):
        with open(path, "wb") as f:
            np.savez(f, **arrays)
    return write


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


# ----------------------------------------------------------------------------------------- the fit

def fit(out, rows, fit_cubes):
    """Return the basis dict. Reads pca_basis.npz if it exists, else fits and saves it."""
    basis_file = out / "pca_basis.npz"
    if basis_file.is_file():
        return load_basis(basis_file)

    state_file = out / "fit_state.npz"
    n, s, S, done, load_s, acc_s = 0, np.zeros(N_BANDS), np.zeros((N_BANDS, N_BANDS)), 0, 0.0, 0.0
    if state_file.is_file():
        with np.load(state_file) as st:                    # closed before the file is replaced, which Windows needs
            n, s, S, done, load_s, acc_s = int(st["n"]), st["s"].copy(), st["S"].copy(), int(st["done"]), float(st["load_s"]), float(st["acc_s"])
        print(f"fit: resuming after {done} of {len(fit_cubes)} cubes")

    t_fit = time.perf_counter()
    for i in range(done, len(fit_cubes)):
        t0 = time.perf_counter()
        x, mask, _ = load_cube(rows[fit_cubes[i]])
        load_s += time.perf_counter() - t0

        t0 = time.perf_counter()
        xv = x[mask]
        for j in range(0, len(xv), CHUNK):
            c = xv[j:j + CHUNK].astype(np.float64)
            s += c.sum(axis=0)
            S += c.T @ c
        n += len(xv)
        acc_s += time.perf_counter() - t0
        done = i + 1

        if done % CHECKPOINT == 0 or done == len(fit_cubes):
            write_atomic(state_file, save_npz(n=np.int64(n), s=s, S=S, done=np.int64(done),
                                              load_s=load_s, acc_s=acc_s))
        line = f"fit {done} of {len(fit_cubes)} cubes  {fit_cubes[i]}  pixels {n}  load {load_s:.0f} s  sums {acc_s:.0f} s"
        print(line, flush=True)
        write_text(out / "fit_progress.txt", line + f"\nupdated: {datetime.now().isoformat(timespec='seconds')}\n")

    t0 = time.perf_counter()
    mean = s / n
    cov = S / n - np.outer(mean, mean)
    cov = (cov + cov.T) / 2
    w, v = np.linalg.eigh(cov)
    w, v = w[::-1], v[:, ::-1]                                   # largest first
    comps = v.T.copy()                                           # one component per row
    flip = np.sign(comps[np.arange(N_BANDS), np.abs(comps).argmax(axis=1)])
    comps *= flip[:, None]                                       # sign fixed: the largest loading is positive
    w = np.clip(w, 0.0, None)
    cum = np.cumsum(w) / w.sum()
    k = int(np.searchsorted(cum, VARIANCE) + 1)
    eig_s = time.perf_counter() - t0

    write_atomic(basis_file, save_npz(mean=mean, components=comps, eigenvalues=w, k=np.int64(k), n_pixels=np.int64(n)))
    info = {
        "k": k, "variance_target": VARIANCE, "cumulative_variance_at_k": float(cum[k - 1]),
        "fit_cubes": len(fit_cubes), "fit_pixels": int(n),
        "cumulative_variance": {str(m): float(cum[m - 1]) for m in (1, 2, 3, 5, 8, 10, 15, 20, 30, k, 50, 63, 75, 100, 150)},
        "basis_bytes_fp32": 4 * (N_BANDS + k * N_BANDS),
        "fit_load_s": load_s, "fit_acc_s": acc_s, "fit_eig_s": eig_s, "fit_total_s": load_s + acc_s + eig_s,
        "finished": datetime.now().isoformat(timespec="seconds"),
    }
    write_text(out / "pca_fit.json", json.dumps(info, indent=1))
    print(f"fit finished: k = {k} for {VARIANCE:.0%} variance, {n} pixels from {len(fit_cubes)} cubes, "
          f"{load_s + acc_s + eig_s:.0f} s", flush=True)
    return load_basis(basis_file)


def load_basis(path):
    with np.load(path) as b:
        return {"mean": b["mean"], "components": b["components"], "eigenvalues": b["eigenvalues"], "k": int(b["k"])}


# ------------------------------------------------------------------------------- the cubes

def is_done(out, cube_id, k):
    patches = out / "patches" / f"{cube_id}.npy"
    record = out / "records" / f"{cube_id}.json"
    if not (record.is_file() and patches.is_file()):
        return False
    return patches.stat().st_size >= 4 * N_PATCHES * PATCH_SIZE * PATCH_SIZE * k and json.loads(record.read_text(encoding="utf-8")).get("k") == k


def score(x, y, mask, in_patch):
    out = {}
    for prefix, m in (("", mask), ("patch_", in_patch)):
        out[prefix + "psnr_db"] = psnr(x, y, m)
        out[prefix + "ssim"] = ssim(x, y, m)
        out[prefix + "sam_rad"] = sam(x, y, m)
    return out


def project_one(row, out, basis, mu, bk):
    cube_id, k = row.Cube_ID, basis["k"]
    t_start = time.perf_counter()

    t0 = time.perf_counter()
    x_np, mask_np, n_filled = load_cube(row)
    load_s = time.perf_counter() - t0

    reset_peak()
    x, mask = torch.from_numpy(x_np).to(DEVICE), torch.from_numpy(mask_np).to(DEVICE)
    t0 = clock()
    z = (x - mu) @ bk.T                                           # scores, (1024, 1024, k)
    project_s = clock() - t0

    t0 = clock()
    patches = torch.stack([z[r:r + PATCH_SIZE, c:c + PATCH_SIZE] for c, r in CORNERS]).cpu().numpy()
    cut_s = clock() - t0
    shape = (N_PATCHES, PATCH_SIZE, PATCH_SIZE, k)
    assert patches.shape == shape and patches.dtype == np.float32, f"{cube_id}: {patches.shape} {patches.dtype}"
    assert np.isfinite(patches).all(), f"{cube_id}: non-finite scores in the patches"
    assert all(mask_np[r:r + PATCH_SIZE, c:c + PATCH_SIZE].all() for c, r in CORNERS), f"{cube_id}: invalid pixel left in a patch"

    t0 = clock()
    y = (z @ bk + mu).clamp_(0.0, 1.0)                            # decoded ROI
    recon_s = clock() - t0
    del z

    t0 = clock()
    results = score(x, y, mask, mask & patch_mask(DEVICE))
    score_s = clock() - t0
    gpu_peak_gb = peak_gb()
    del x, y

    t0 = time.perf_counter()
    write_atomic(out / "patches" / f"{cube_id}.npy", save_npy(patches))
    write_s = time.perf_counter() - t0

    roi_scores_bytes = 4 * ROI_SIZE * ROI_SIZE * k
    record = {
        "cube": cube_id, "sample_id": int(row.Sample_ID), "day": int(row.Day), "side": int(row.Side),
        "stage": row.Stage, "label": int(row.Label_6Class), "split": row.Split,
        "integration_ms": float(row.Integration_time_ms),
        "filled_pixels": int(n_filled), "invalid_pct": float(100 * (1 - mask_np.mean())),
        "k": k, "patch_bytes": int(patches.nbytes), "roi_scores_bytes": roi_scores_bytes,
        "roi_bytes_fp32": ROI_BYTES_FP32, "compression_ratio": ROI_BYTES_FP32 / roi_scores_bytes,
        "patch_min": float(patches.min()), "patch_max": float(patches.max()),
        "patch_sha256": hashlib.sha256(patches.tobytes()).hexdigest(),
        **results,
        "load_s": load_s, "project_s": project_s, "cut_s": cut_s, "recon_s": recon_s, "score_s": score_s,
        "write_s": write_s, "gpu_peak_gb": gpu_peak_gb,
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
        write_atomic(out / "pca_runs.csv", lambda p: pd.DataFrame(records).to_csv(p, index=False))
    except PermissionError:
        print("  note: pca_runs.csv is open in another program; it will be updated later")


def keep_awake():
    """Ask Windows not to sleep while this script runs. Does not block update restarts."""
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(ROOT / "results" / "03_datasets" / "pca"))
    ap.add_argument("--cubes", nargs="+", help="Cube_IDs to project (default: all)")
    ap.add_argument("--fit-limit", type=int, help="fit on the first n training cubes only, for a trial")
    args = ap.parse_args()

    df = pd.read_csv(DATA / "HSI_DATASET_master.csv")
    order = list(df.Cube_ID)
    rows = {r.Cube_ID: r for r in df.itertuples()}
    wanted = args.cubes or order
    unknown = [c for c in wanted if c not in rows]
    if unknown:
        sys.exit(f"Not in the master CSV: {unknown}")
    fit_cubes = [c for c in order if rows[c].Split == "train"]
    if args.fit_limit:
        fit_cubes = fit_cubes[:args.fit_limit]

    out = Path(args.out).resolve()
    for sub in ("patches", "records"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    settings, settings_file = make_settings(fit_cubes), out / "settings.json"
    if settings_file.is_file():
        if json.loads(settings_file.read_text(encoding="utf-8")) != settings:
            sys.exit(f"Settings differ from those in {settings_file}. Use another --out folder.")
    else:
        write_text(settings_file, json.dumps(settings, indent=1))
    keep_awake()

    basis = fit(out, rows, fit_cubes)
    k = basis["k"]
    mu = torch.from_numpy(basis["mean"].astype(np.float32)).to(DEVICE)
    bk = torch.from_numpy(basis["components"][:k].astype(np.float32)).to(DEVICE)

    todo = [c for c in wanted if not is_done(out, c, k)]
    n_done = len(wanted) - len(todo)
    print(f"k = {k} | {len(wanted)} cubes | {n_done} already finished | {len(todo)} to do | device {DEVICE} | output: {out}")
    if not todo:
        write_table(out, order)
        return

    spent, failed, in_a_row = [], [], 0
    for i, cube_id in enumerate(todo, 1):
        t0 = time.perf_counter()
        try:
            r = project_one(rows[cube_id], out, basis, mu, bk)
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
        line = (f"[{i}/{len(todo)}] {cube_id}  psnr {r['psnr_db']:.2f} dB  project {r['project_s']:.2f} s  "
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
