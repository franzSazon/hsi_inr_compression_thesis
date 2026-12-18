"""File helpers shared by the JPEG scripts. No torch."""
import os

import numpy as np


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


def cut_patches(y, corners, size):
    """Stack the square patches of a (H, W, bands) array. corners are (column, row) pairs inside the ROI."""
    return np.stack([y[r:r + size, c:c + size] for c, r in corners])
