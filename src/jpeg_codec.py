"""JPEG coding of one cube, for the JPEG arm of the classification datasets. No torch, so it can be tested anywhere.

Each of the 150 bands of the ROI is stored as its own grayscale 8 bit baseline JPEG. A band is coded alone: the
other bands are not used. The stored size of a cube is the sum of the byte counts of its 150 JPEG files, headers
included. The valid-pixel mask is not counted, as for the SIREN and PCA arms.

The input is the ROI as loaded by src.loading.load_cube: float32, clipped to 0 to 1, invalid pixels left as zeros.
Nothing is filled before coding. Decoding gives the whole ROI back as float32, 8 bit value divided by 255.

Times are in seconds. prep8_s is the rounding to 8 bit and the split into bands, encode_s is the JPEG coding of
the 150 bands, decode_s is the JPEG decoding of the 150 bands and the conversion to float32. The PCA-style
reading of "encoding time" for this arm is prep8_s plus encode_s, and of "decoding time" is decode_s.
Pillow holds the Python lock while it encodes, so threads do not speed the encoding up. Both loops run in one
thread, and the times are single-core times.
"""
import hashlib
import io
import time

import numpy as np
import PIL
from PIL import Image, features

SETTINGS = {
    "unit": "one grayscale JPEG per band, 150 per cube, each band coded alone",
    "to_8_bit": "round half to even of value times 255, values already clipped to 0 to 1",
    "encoder": "Pillow save, format JPEG, mode L, baseline, optimized Huffman tables, "
               "standard quantization tables scaled by the quality",
    "decoder": "Pillow open, 8 bit value divided by 255 as float32",
    "size": "sum of the byte counts of the 150 JPEG files, headers included, valid mask not counted",
}


def library_versions():
    """Versions that decide the encoded bytes. Recorded in settings.json and compared at every restart."""
    return {"pillow": PIL.__version__, "libjpeg": features.version("jpg"),
            "libjpeg_turbo": features.version("libjpeg_turbo")}


def to_bands_u8(x):
    """ROI (H, W, bands) float32 in 0 to 1 to uint8 (bands, H, W), C-contiguous."""
    return np.ascontiguousarray(np.rint(x * np.float32(255.0)).astype(np.uint8).transpose(2, 0, 1))


def encode_bands(u8, quality):
    """JPEG-encode every band. Returns the list of byte strings and the time taken."""
    t0 = time.perf_counter()
    streams = []
    for band in u8:
        buf = io.BytesIO()
        Image.fromarray(band).save(buf, format="JPEG", quality=int(quality), optimize=True, progressive=False)
        streams.append(buf.getvalue())
    return streams, time.perf_counter() - t0


def decode_bands(streams, height, width):
    """Decode the byte strings to a float32 ROI (H, W, bands) in 0 to 1. Returns it and the time taken."""
    t0 = time.perf_counter()
    u8 = np.empty((len(streams), height, width), dtype=np.uint8)
    for i, s in enumerate(streams):
        with Image.open(io.BytesIO(s)) as im:
            if im.mode != "L" or im.size != (width, height):
                raise ValueError(f"band {i}: decoded mode {im.mode} size {im.size}, expected L {(width, height)}")
            u8[i] = np.asarray(im)
    y = np.ascontiguousarray(u8.transpose(1, 2, 0)).astype(np.float32)
    y /= np.float32(255.0)
    return y, time.perf_counter() - t0


def streams_sha256(streams):
    h = hashlib.sha256()
    for s in streams:
        h.update(s)
    return h.hexdigest()


def size_fields(streams, height, width):
    """Stored size of one cube. bpppb is bits per pixel per band, as for the SIREN."""
    sizes = [len(s) for s in streams]
    total = sum(sizes)
    roi_bytes_fp32 = 4 * height * width * len(streams)
    return {
        "total_bytes": total,
        "bpppb": 8.0 * total / (height * width * len(streams)),
        "roi_bytes_fp32": roi_bytes_fp32,
        "compression_ratio": roi_bytes_fp32 / total,
        "band_bytes": sizes,
    }
