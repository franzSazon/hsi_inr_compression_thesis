"""Writes the small sample files that the Compare page of the app needs.

Usage, from the repository folder: python scripts/export_app_samples.py
Needs the four patch datasets in results/03_datasets. Reads them only. Writes to app/samples:
  <cube>.npz        the nine patches of one test cube in four versions, 8 bit, about 30 of the 150 bands,
                    with the PSNR and the mean spectra from the full data
  detail_kept.csv   how much spatial detail each method keeps, over all test cubes, as in notebook 04d
The cubes are the first test cube of each stage in the order of the names, as in notebook 04d.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
D3 = ROOT / "results" / "03_datasets"
OUT = ROOT / "app" / "samples"
VERSIONS = ("raw", "siren", "jpeg_q17", "pca")
WAVELENGTHS = np.linspace(470, 900, 150)
RGB = [int(np.abs(WAVELENGTHS - nm).argmin()) for nm in (640, 550, 470)]
BANDS = sorted(set(range(0, 150, 5)) | {149} | set(RGB))
EDGES = np.linspace(0, 0.5, 11)                    # cycles per pixel

basis = np.load(D3 / "pca" / "pca_basis.npz")
K = int(basis["k"])
MEAN, COMP = basis["mean"].astype(np.float32), basis["components"][:K].astype(np.float32)


def load(version, cube):
    a = np.load(D3 / version / "patches" / f"{cube}.npy")
    return np.clip(a @ COMP + MEAN, 0, 1) if version == "pca" else a


def psnr(a, b):
    return float(-10 * np.log10(((a.astype(np.float64) - b.astype(np.float64)) ** 2).mean()))


def main():
    m = pd.read_csv(ROOT / "data" / "HSI_DATASET_master.csv")
    test = m[m.Split == "test"].sort_values("Cube_ID")
    missing = [f"{v}/{c}" for v in VERSIONS for c in test.Cube_ID if not (D3 / v / "patches" / f"{c}.npy").is_file()]
    if missing:
        raise SystemExit(f"{len(missing)} patch files missing, first: {missing[0]}")
    OUT.mkdir(parents=True, exist_ok=True)

    stored = pd.read_csv(D3 / "pca" / "pca_runs.csv").set_index("cube").patch_psnr_db
    for stage, rows in test.groupby("Stage"):
        cube = rows.Cube_ID.iloc[0]
        data = {v: load(v, cube) for v in VERSIONS}
        assert abs(psnr(data["pca"], data["raw"]) - stored[cube]) < 1e-3, f"{cube}: rebuilt PCA patches differ from the stored PSNR"
        out = {"stage": stage, "bands": np.array(BANDS)}
        for v, a in data.items():
            out[v] = np.rint(a[..., BANDS] * 255).astype(np.uint8)
            out[f"{v}_mean"] = a.mean((1, 2)).astype(np.float32)
            if v != "raw":
                out[f"{v}_psnr"] = psnr(a, data["raw"])
        np.savez_compressed(OUT / f"{cube}.npz", **out)
        print(f"{stage} {cube}: {(OUT / f'{cube}.npz').stat().st_size / 1e6:.2f} MB")

    fy, fx = np.meshgrid(np.fft.fftfreq(32), np.fft.fftfreq(32), indexing="ij")
    ring = np.digitize(np.hypot(fy, fx), EDGES, right=True) - 1
    ring[0, 0] = -1
    rings = [ring == i for i in range(len(EDGES) - 1)]
    kept, agree = {v: [] for v in VERSIONS[1:]}, {v: [] for v in VERSIONS[1:]}
    for cube in test.Cube_ID:
        X = np.fft.fft2(load("raw", cube), axes=(1, 2))
        for v in kept:
            Y = np.fft.fft2(load(v, cube), axes=(1, 2))
            powers = (np.abs(X) ** 2).sum((0, 3)), (np.abs(Y) ** 2).sum((0, 3)), (X * Y.conj()).real.sum((0, 3))
            sx, sy, sc = (np.array([q[r].sum() for r in rings]) for q in powers)
            kept[v].append(sy / sx)
            agree[v].append(sc / np.sqrt(sx * sy))
    rows = []
    for v in kept:
        for name, data in (("kept", np.array(kept[v])), ("agreement", np.array(agree[v]))):
            for i, f in enumerate((EDGES[1:] + EDGES[:-1]) / 2):
                p5, p50, p95 = np.percentile(data[:, i], [5, 50, 95])
                rows.append({"version": v, "cycles_per_pixel": round(f, 4), "measure": name, "p5": p5, "median": p50, "p95": p95})
    t = pd.DataFrame(rows).pivot(index=["version", "cycles_per_pixel"], columns="measure", values=["p5", "median", "p95"])
    t.columns = [f"{m}_{s}" for s, m in t.columns]
    t.reset_index().to_csv(OUT / "detail_kept.csv", index=False)
    print(f"detail_kept.csv from {len(test)} test cubes\nWritten to {OUT}")


if __name__ == "__main__":
    main()
