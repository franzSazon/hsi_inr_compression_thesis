"""Raw against decoded comparison of one cube. Shared by notebook 02b and the paper notebook.

compare_cube loads the preprocessed cube, decodes the whole ROI from the stored FP16 weights, and reads the stored
patch file. It returns the pictures and numbers that the figures need. Nothing is written to disk.
"""
import numpy as np

from . import siren
from .loading import PATCH_SIZE, ROI, ROI_X, ROI_Y, load_cube, open_cube

RGB_NM = (640, 550, 470)            # the bands nearest these wavelengths become red, green and blue
SPECTRA_PATCHES = (0, 4, 8)         # patches 1, 5 and 9, counted from 0
NO_DATA = (0.82, 0.82, 0.82)        # grey for invalid pixels
P = PATCH_SIZE
CORNERS = [(px - ROI_X, py - ROI_Y) for px, py in ROI["patch_corners_xy"]]   # column and row of each patch inside the ROI


def wavelengths(row):
    """Band centres of a cube. Returns the array and where it came from."""
    try:
        centers = np.array(open_cube(row)[0].bands.centers, dtype=float)
        if centers.size == siren.N_BANDS:
            return centers, "cube header"
    except Exception:
        pass
    return np.linspace(row.Wavelength_min_nm, row.Wavelength_max_nm, siren.N_BANDS), "master csv, evenly spaced"


def rgb_bands(wl, nm=RGB_NM):
    return [int(np.abs(wl - v).argmin()) for v in nm]


def to_rgb(a, idx, lo, hi, valid=None):
    out = np.clip((a[..., idx] - lo) / (hi - lo), 0, 1)
    if valid is not None:
        out[~valid] = NO_DATA
    return out


def compare_cube(row, run_dir, device, idx):
    """row is one master row from itertuples. idx are the three false colour band numbers."""
    cube_id = row.Cube_ID
    x, mask, n_filled = load_cube(row)
    model = siren.model_from_state(siren.load_weights(run_dir / "weights" / f"{cube_id}.bin"), device)
    y = siren.decode_roi(model).cpu().numpy()
    del model
    lo, hi = np.percentile(x[..., idx][mask], [1, 99], axis=0)
    hi = np.maximum(hi, lo + 1e-6)

    raw_p = np.stack([x[r0:r0 + P, c0:c0 + P] for c0, r0 in CORNERS])
    stored_p = np.load(run_dir / "patches" / f"{cube_id}.npy")
    assert stored_p.shape == raw_p.shape, f"{cube_id}: stored patches {stored_p.shape}, expected {raw_p.shape}"
    centre = [(CORNERS[i][1] + P // 2, CORNERS[i][0] + P // 2) for i in SPECTRA_PATCHES]
    out = {
        "rgb_raw": to_rgb(x, idx, lo, hi, mask), "rgb_dec": to_rgb(y, idx, lo, hi, mask),
        "patch_rgb_raw": to_rgb(raw_p, idx, lo, hi), "patch_rgb_dec": to_rgb(stored_p, idx, lo, hi),
        "patch_err": np.sqrt(((raw_p - stored_p) ** 2).mean(axis=3)),
        "patch_vs_decode": max(float(np.abs(stored_p[i] - y[r0:r0 + P, c0:c0 + P]).max()) for i, (c0, r0) in enumerate(CORNERS)),
        "spectra": [(x[r, c].copy(), y[r, c].copy()) for r, c in centre],
        "filled": n_filled,
    }
    d = x - y
    np.square(d, out=d)
    err = np.sqrt(d.mean(axis=2))
    d[~mask] = 0
    n = int(mask.sum())
    out["psnr_here"] = float(-10 * np.log10(d.sum(dtype=np.float64) / (n * d.shape[2])))
    out["band_rmse"] = np.sqrt(d.sum(axis=(0, 1), dtype=np.float64) / n)
    err[~mask] = np.nan
    out["err"] = err
    out["err_sample"] = err[mask][::16].copy()
    return out
