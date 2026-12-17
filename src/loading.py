"""Loading of one cube's region of interest (ROI), for the SIREN, raw-patch and PCA arms.

Moved from notebooks/01_siren_architecture_search.ipynb with the same logic.
A pixel is invalid if any band is invalid. Values are clipped to [0, 1]. Invalid
pixels inside the nine patches are filled with the median of valid neighbours.
"""
import json
from pathlib import Path

import numpy as np
from spectral.io import envi

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
ROI = json.loads((ROOT / "configs" / "roi.json").read_text())
ROI_X, ROI_Y, ROI_SIZE = ROI["roi_x"], ROI["roi_y"], ROI["roi_size"]
PATCH_SIZE = ROI["patch_size"]


def open_cube(row):
    img = envi.open(str(DATA / row.Hdr_path), image=str(DATA / row.Raw_path))
    return img, img.open_memmap(interleave="bip")


def valid_values(a):
    return np.isfinite(a) & (np.abs(a) <= ROI["invalid_above"])


def fill_patches(x, mask):
    # Fill invalid pixels in the nine patches from valid neighbours. Edits x and mask.
    filled = []
    for px, py in ROI["patch_corners_xy"]:
        x0, y0 = px - ROI_X, py - ROI_Y
        for r, c in np.argwhere(~mask[y0:y0 + PATCH_SIZE, x0:x0 + PATCH_SIZE]) + (y0, x0):
            for k in range(1, 8):                      # widen until a valid neighbour exists
                rs, cs = slice(max(r - k, 0), r + k + 1), slice(max(c - k, 0), c + k + 1)
                if mask[rs, cs].any():
                    break
            assert mask[rs, cs].any(), "no valid neighbour"
            filled.append((r, c, np.median(x[rs, cs][mask[rs, cs]], axis=0)))
    for r, c, value in filled:                         # applied after, so fills do not feed each other
        x[r, c] = value
        mask[r, c] = True
    return len(filled)


def load_cube(row):
    """Return the clipped ROI (H, W, 150), the valid-pixel mask (H, W) and the number of filled pixels.

    `row` is one row of data/HSI_DATASET_master.csv, with Hdr_path and Raw_path.
    """
    _, c = open_cube(row)
    x = np.array(c[ROI_Y:ROI_Y + ROI_SIZE, ROI_X:ROI_X + ROI_SIZE, :], dtype=np.float32)
    mask = valid_values(x).all(axis=2)
    x[~mask] = 0.0                                     # placeholder, never scored or trained on
    np.clip(x, 0.0, 1.0, out=x)
    n_filled = fill_patches(x, mask)
    return x, mask, n_filled
