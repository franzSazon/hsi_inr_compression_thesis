"""SIREN that maps a pixel position (x, y) to 150 band values, and how it is fit to one cube's ROI.

Setting chosen in notebooks/01_siren_architecture_search.ipynb. The model, initialisation,
training loop and weight selection follow that notebook.
"""
import time

import numpy as np
import torch
import torch.nn as nn

from src.loading import ROI_SIZE

N_BANDS = 150
DEPTH, WIDTH = 8, 46          # 24,484 parameters
LR, W0 = 1e-4, 20
BATCH = 8192                  # pixels per training step
PROBE_EVERY = 500
PROBE_PIXELS = 2048
DECODE_PIXELS = 65536         # pixels per decoding chunk
SEED = 0


class Siren(nn.Module):
    # depth = hidden-to-hidden layers after the first one
    def __init__(self, in_dim=2, out_dim=N_BANDS, width=WIDTH, depth=DEPTH, w0=W0):
        super().__init__()
        dims = [in_dim] + [width] * (depth + 1) + [out_dim]
        self.layers = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:]))
        self.w0 = w0
        with torch.no_grad():
            self.layers[0].weight.uniform_(-1 / in_dim, 1 / in_dim)
            bound = np.sqrt(6 / width) / w0
            for layer in self.layers[1:]:
                layer.weight.uniform_(-bound, bound)

    def forward(self, t):
        for layer in self.layers[:-1]:
            t = torch.sin(self.w0 * layer(t))
        return self.layers[-1](t)


def sync(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize()


def axis(device):
    return torch.linspace(-1, 1, ROI_SIZE, device=device)


@torch.no_grad()
def decode(model, rows, cols):
    """Spectra in [0, 1] at the given ROI pixels, shape (N, 150). Used for the full ROI and for patches."""
    lin = axis(rows.device)
    out = torch.empty(len(rows), N_BANDS, device=rows.device)
    for i in range(0, len(rows), DECODE_PIXELS):
        r, c = rows[i:i + DECODE_PIXELS], cols[i:i + DECODE_PIXELS]
        out[i:i + DECODE_PIXELS] = (model(torch.stack([lin[r], lin[c]], dim=1)) + 1) / 2
    return out.clamp_(0, 1)


def decode_roi(model):
    """The whole ROI, shape (H, W, 150), on the model's device."""
    grid = torch.arange(ROI_SIZE, device=next(model.parameters()).device)
    y = decode(model, grid.repeat_interleave(ROI_SIZE), grid.repeat(ROI_SIZE))
    return y.reshape(ROI_SIZE, ROI_SIZE, N_BANDS)


def model_from_state(state, device, fp16=False):
    """A model with these weights. With fp16=True the weights are rounded to FP16 first."""
    model = Siren().to(device)
    model.load_state_dict({k: v.half().float() for k, v in state.items()} if fp16 else state)
    return model


def encode(x, mask, steps, seed=SEED, checkpoints=()):
    """Fit one SIREN to the valid pixels of x (H, W, 150), already on the training device.

    Every PROBE_EVERY steps PSNR is measured on 2,048 valid pixels and the best weights are kept.
    Returns a dict with:
      checkpoints: {step: {"state", "best_step", "train_s"}} for the last step and any step
                   listed in `checkpoints`, each holding the best weights up to that step
      curve: [(step, probe PSNR)]
      train_gpu_gb: peak memory allocated by PyTorch during training (includes x)
    train_s covers training and probing only.
    """
    device = x.device
    wanted = set(checkpoints) | {steps}
    assert all(s == steps or (0 < s < steps and s % PROBE_EVERY == 0) for s in wanted), "bad checkpoint"

    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    model = Siren().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    lin = axis(device)
    pix = mask.flatten().nonzero()[:, 0]
    probe = pix[torch.randperm(len(pix), device=device)[:PROBE_PIXELS]]
    pr, pc = probe // ROI_SIZE, probe % ROI_SIZE
    snapshot = lambda: {k: v.detach().clone() for k, v in model.state_dict().items()}
    best, best_state, best_step, curve, saved = -np.inf, snapshot(), 0, [], {}

    sync(device); t0 = time.perf_counter()
    for step in range(1, steps + 1):
        k = pix[torch.randint(len(pix), (BATCH,), device=device)]
        r, c = k // ROI_SIZE, k % ROI_SIZE
        out = model(torch.stack([lin[r], lin[c]], dim=1))
        loss = ((out - (2 * x[r, c] - 1)) ** 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % PROBE_EVERY == 0 or step == steps:
            mse = ((decode(model, pr, pc) - x[pr, pc]) ** 2).mean().item()
            value = -10 * np.log10(mse)
            curve.append((step, value))
            if value > best:
                best, best_state, best_step = value, snapshot(), step
        if step in wanted:
            sync(device)
            saved[step] = {"state": best_state, "best_step": best_step, "train_s": time.perf_counter() - t0}

    peak = torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else 0.0
    return {"checkpoints": saved, "curve": curve, "train_gpu_gb": peak}


def save_weights(state, path):
    """Write the weights as little-endian FP16, nothing else: 2 bytes per parameter."""
    flat = np.concatenate([v.detach().half().cpu().numpy().ravel() for v in state.values()])
    with open(path, "wb") as f:
        f.write(flat.astype("<f2").tobytes())


def load_weights(path):
    """Read a file from save_weights. Returns a state dict with FP32 tensors holding the FP16 values."""
    flat = np.fromfile(path, dtype="<f2")
    shapes = {k: v.shape for k, v in Siren().state_dict().items()}
    assert flat.size == sum(s.numel() for s in shapes.values()), f"wrong size: {path}"
    state, i = {}, 0
    for k, s in shapes.items():
        state[k] = torch.from_numpy(flat[i:i + s.numel()].astype(np.float32)).reshape(s)
        i += s.numel()
    return state
