"""Reconstruction scores on valid ROI pixels, as coded in notebooks/01_siren_architecture_search.ipynb.

PSNR: data range 1.0, one MSE over all pixels and bands.
SSIM: 11x11 Gaussian window (sigma 1.5) per band, only windows with no invalid pixel.
SAM:  mean angle per pixel, radians.

For patch scores pass `mask & patch_mask(device)`. SSIM then uses only windows that
lie fully inside a patch, pooled over the nine patches.
"""
import numpy as np
import torch
import torch.nn.functional as F

from src.loading import PATCH_SIZE, ROI, ROI_SIZE, ROI_X, ROI_Y

CHUNK = 64          # image rows at a time, to limit GPU memory


def patch_mask(device):
    out = torch.zeros(ROI_SIZE, ROI_SIZE, dtype=torch.bool, device=device)
    for px, py in ROI["patch_corners_xy"]:
        out[py - ROI_Y:py - ROI_Y + PATCH_SIZE, px - ROI_X:px - ROI_X + PATCH_SIZE] = True
    return out


def psnr(x, y, mask):
    se, n = 0.0, 0
    for i in range(0, x.shape[0], CHUNK):
        m = mask[i:i + CHUNK]
        d = x[i:i + CHUNK][m] - y[i:i + CHUNK][m]
        se += d.double().pow(2).sum().item()
        n += d.numel()
    return float("inf") if se == 0 else 10 * float(np.log10(n / se))


def sam(x, y, mask):
    total, n = 0.0, 0
    for i in range(0, x.shape[0], CHUNK):
        m = mask[i:i + CHUNK]
        a = F.normalize(x[i:i + CHUNK][m].double(), dim=1)
        b = F.normalize(y[i:i + CHUNK][m].double(), dim=1)
        angle = 2 * torch.atan2((a - b).norm(dim=1), (a + b).norm(dim=1))
        total += angle.sum().item()
        n += angle.numel()
    return total / n


def ssim(x, y, mask, size=11, sigma=1.5):
    g = torch.exp(-(torch.arange(size, device=x.device) - size // 2).double() ** 2 / (2 * sigma ** 2))
    g = g / g.sum()
    gv, gh = g.view(1, 1, size, 1), g.view(1, 1, 1, size)
    blur = lambda t: F.conv2d(F.conv2d(t, gv), gh)
    use = F.max_pool2d((~mask)[None, None].float(), size, stride=1)[0, 0] == 0    # windows with no invalid pixel
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    total = 0.0
    for b0 in range(0, x.shape[2], 5):                 # 5 bands at a time
        a = x[:, :, b0:b0 + 5].permute(2, 0, 1)[:, None].double()
        b = y[:, :, b0:b0 + 5].permute(2, 0, 1)[:, None].double()
        ma, mb = blur(a), blur(b)
        va, vb, cov = blur(a * a) - ma * ma, blur(b * b) - mb * mb, blur(a * b) - ma * mb
        s = ((2 * ma * mb + c1) * (2 * cov + c2)) / ((ma ** 2 + mb ** 2 + c1) * (va + vb + c2))
        total += s[:, 0][:, use].sum().item()
    return total / (int(use.sum()) * x.shape[2])


def scores(x, y, mask):
    y = y.clamp(0, 1)
    return {"psnr_db": psnr(x, y, mask), "ssim": ssim(x, y, mask), "sam_rad": sam(x, y, mask)}
