"""Train MD-AlexNet on one patch dataset with one seed. Safe to stop and run again.

Usage, from the repository root:
    python scripts/train_classifier.py --dataset raw --data-root /content/data \
        --out-root /content/drive/MyDrive/thesis_datasets/04_classify --seed 0
    add --trial-epochs 3 for a short timing trial, which never reads the test set.
    add --tune to compare setups on validation only, which never reads the test set.
    --variant picks the setup: base (the agreed one, default), std, std_bn, std_decay,
    std_aug or std_decay_aug.

Data: <data-root>/<dataset>/patches/<cube>.npy, shape (9, 32, 32, C), float32.
The split and labels come from data/HSI_DATASET_master.csv only, columns Split and Label_6Class.
Each patch is one training sample with its cube's label. In the base setup inputs are used as stored.
The other variants depart from the paper, and each adds to standardization:
    std        each channel minus the training patches' mean, divided by their standard deviation
    std_bn     std plus batch normalization in the model
    std_decay  std plus a cosine learning rate decay from the starting rate towards 0
    std_aug    std plus random flips and 90 degree rotations of the training patches
    std_decay_aug  std_decay plus random flips and 90 degree rotations of the training patches

Per epoch: train on the shuffled training patches, then score the validation set per patch and
per cube. A cube's prediction is the mean of its nine softmax outputs. The model kept for testing
is the epoch with the highest validation per-cube macro F1, the earliest on ties.
The test set is loaded and scored once, after the last epoch, with that model.

Output, in <out-root>/<dataset>/seed<seed> for base, <variant>_seed<seed> otherwise, with trial_ in
front for a trial, or in <out-root>/<dataset>/tune/<variant>_seed<seed> with --tune:
    config.json        settings that must not change on resume, written once
    ckpt.pt            model, optimizer, random states, history and best model, every --ckpt-every,
                       default 25,
                       epochs, removed when the run finishes
    history.csv        one row per epoch
    sessions.json      GPU, versions, code hashes and epochs of each session
    best_model.pt      weights of the kept model, at the end
    predictions.npz    softmax outputs of every val and test patch, cube ids and labels, at the end
    result.json        written last, marks the run as finished
Every file is written to a temporary name first and then renamed.
"""
import argparse
import datetime as dt
import hashlib
import io
import json
import math
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.md_alexnet import MDAlexNet, n_parameters  # noqa: E402

MASTER = ROOT / "data" / "HSI_DATASET_master.csv"
DATASETS = ("raw", "pca", "jpeg_q01", "jpeg_q17", "siren")
N_CLASSES, N_PATCHES, PATCH = 6, 9, 32
VARIANTS = {"base": {}, "std": {"standardize": True}, "std_bn": {"standardize": True, "batch_norm": True},
            "std_decay": {"standardize": True, "cosine_decay": True},
            "std_aug": {"standardize": True, "augment": True},
            "std_decay_aug": {"standardize": True, "cosine_decay": True, "augment": True}}
CODE_FILES = ("src/md_alexnet.py", "scripts/train_classifier.py")


# ---------- small helpers ----------

def now():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_atomic(path, data):
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def write_json(path, obj):
    write_atomic(path, json.dumps(obj, indent=1).encode("utf-8"))


def save_torch(path, obj):
    buf = io.BytesIO()
    torch.save(obj, buf)
    write_atomic(path, buf.getvalue())


def metrics(y_true, y_pred):
    """Accuracy and macro F1. A class with no true and no predicted samples counts as F1 0."""
    cm = np.zeros((N_CLASSES, N_CLASSES), dtype=np.int64)
    np.add.at(cm, (y_true, y_pred), 1)
    tp = np.diag(cm).astype(float)
    denom = cm.sum(0) + cm.sum(1)
    f1 = np.divide(2 * tp, denom, out=np.zeros(N_CLASSES), where=denom > 0)
    return float(tp.sum() / cm.sum()), float(f1.mean())


def environment(device):
    try:
        commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                                capture_output=True, text=True, timeout=10).stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        commit = "unknown"
    return {
        "started": now(),
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if device.type == "cuda" else None,
        "numpy": np.__version__,
        "git_commit": commit,
        "code_sha256": {f: sha256_file(ROOT / f) for f in CODE_FILES},
    }


# ---------- data ----------

def load_split(data_dir, rows, channels=None):
    """All patches of the given cubes as one (n, C, 32, 32) float32 array, cube by cube."""
    n = len(rows)
    x = None
    for i, cube in enumerate(rows.Cube_ID):
        f = data_dir / "patches" / f"{cube}.npy"
        a = np.load(f)
        if a.dtype != np.float32 or a.ndim != 4 or a.shape[:3] != (N_PATCHES, PATCH, PATCH):
            raise ValueError(f"{f.name} has shape {a.shape} and dtype {a.dtype}")
        if x is None:
            channels = a.shape[3] if channels is None else channels
            x = np.empty((n * N_PATCHES, channels, PATCH, PATCH), dtype=np.float32)
        if a.shape[3] != x.shape[1]:
            raise ValueError(f"{f.name} has {a.shape[3]} channels, expected {x.shape[1]}")
        x[i * N_PATCHES:(i + 1) * N_PATCHES] = a.transpose(0, 3, 1, 2)
    if not np.isfinite(x).all():
        raise ValueError("non-finite values in the patches")
    y = np.repeat(rows.Label_6Class.to_numpy() - 1, N_PATCHES)     # labels 1..6 to 0..5
    return x, y


def split_rows(split):
    m = pd.read_csv(MASTER)
    rows = m[m.Split == split].sort_values("Cube_ID").reset_index(drop=True)
    assert set(rows.Label_6Class) <= set(range(1, N_CLASSES + 1)), "labels outside 1..6"
    return rows


# ---------- training and scoring ----------

@torch.no_grad()
def predict(model, x, batch=1000):
    model.eval()
    out = [F.softmax(model(x[i:i + batch]), dim=1) for i in range(0, len(x), batch)]
    return torch.cat(out).double().cpu().numpy()


def score(probs, y):
    """Loss and metrics per patch, and metrics per cube from the mean of each cube's nine outputs."""
    loss = float(-np.log(np.clip(probs[np.arange(len(y)), y], 1e-12, None)).mean())
    p_acc, p_f1 = metrics(y, probs.argmax(1))
    cube_probs = probs.reshape(-1, N_PATCHES, N_CLASSES).mean(1)
    cube_y = y[::N_PATCHES]
    c_acc, c_f1 = metrics(cube_y, cube_probs.argmax(1))
    return {"loss": loss, "patch_acc": p_acc, "patch_macro_f1": p_f1,
            "cube_acc": c_acc, "cube_macro_f1": c_f1}


def channel_stats(x):
    """Mean and standard deviation of each channel over all training patches and pixels, in float64."""
    mean = x.mean(axis=(0, 2, 3), dtype=np.float64)
    std = np.sqrt(np.mean([((a - mean[:, None, None]) ** 2).mean(axis=(1, 2)) for a in x], axis=0))
    return mean.astype(np.float32), np.maximum(std, 1e-6).astype(np.float32)


def standardize(x, mean, std):
    """In place, x of shape (n, C, 32, 32)."""
    x -= mean[None, :, None, None]
    x /= std[None, :, None, None]
    return x


def augment(x, choice):
    """Give each patch of a batch one of the 8 flip and 90 degree rotation forms of a square.

    x has shape (n, C, 32, 32) and is changed in place. choice holds n integers from 0 to 7:
    bit 4 transposes, bit 1 flips rows, bit 2 flips columns. 0 leaves the patch as it is.
    """
    for t in range(1, 8):
        idx = torch.nonzero(choice == t).flatten()
        if len(idx) == 0:
            continue
        a = x[idx]
        if t & 4:
            a = a.transpose(2, 3)
        dims = [d for bit, d in ((1, 2), (2, 3)) if t & bit]
        x[idx] = a.flip(dims) if dims else a
    return x


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=DATASETS)
    ap.add_argument("--data-root", required=True, type=Path)
    ap.add_argument("--out-root", required=True, type=Path)
    ap.add_argument("--seed", required=True, type=int)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--trial-epochs", type=int, default=None,
                    help="short timing trial with this many epochs; the test set is not read")
    ap.add_argument("--variant", default="base", choices=list(VARIANTS))
    ap.add_argument("--tune", action="store_true", help="compare setups on validation; the test set is not read")
    ap.add_argument("--ckpt-every", type=int, default=25)
    ap.add_argument("--data-on-cpu", action="store_true", help="keep the arrays in CPU memory")
    ap.add_argument("--allow-cpu", action="store_true", help="for testing the code without a GPU")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu" and not args.allow_cpu:
        sys.exit("No GPU found. Set the Colab runtime to a T4 GPU.")

    trial = args.trial_epochs is not None
    epochs = args.trial_epochs if trial else args.epochs
    name = f"{'trial_' if trial else ''}{'' if args.variant == 'base' else args.variant + '_'}seed{args.seed}"
    if args.tune:
        run = args.out_root / args.dataset / "tune" / f"{'trial_' if trial else ''}{args.variant}_seed{args.seed}"
    else:
        run = args.out_root / args.dataset / name
    use = VARIANTS[args.variant]
    data_dir = args.data_root / args.dataset
    run.mkdir(parents=True, exist_ok=True)

    if (run / "result.json").is_file():
        print(f"Already finished: {run / 'result.json'}")
        return

    # Settings fixed in advance. A resume with any difference is refused.
    config = {
        "dataset": args.dataset, "seed": args.seed, "trial": trial, "epochs": epochs,
        "model": "MD-AlexNet, Garillos-Manliguez and Chiang 2021, Fig. 7",
        "dropout": 0.4, "batch_size": 100, "optimizer": "Adam", "lr": 1e-4,
        "betas": [0.9, 0.999], "eps": 1e-7, "weight_decay": 0.0, "loss": "cross_entropy",
        "augmentation": "none", "input_scaling": "none, patches used as stored",
        "init": "glorot_uniform weights, zero biases", "shuffle": "numpy default_rng([seed, epoch])",
        "select_on": "val_cube_macro_f1, earliest epoch on ties",
        "cube_rule": "mean of the nine patch softmax outputs",
        "label_column": "Label_6Class", "split_column": "Split",
        "master_csv_sha256": sha256_file(MASTER),
        "ckpt_every": args.ckpt_every, "variant": args.variant, "tune": args.tune,
    }
    if use.get("standardize"):
        config["input_scaling"] = "per channel, mean and std of the training patches"
    if use.get("batch_norm"):
        config["model"] += ", with batch normalization (eps 1e-3, momentum 0.01)"
    if use.get("augment"):
        config["augmentation"] = "one of the 8 flip and 90 degree rotation forms per training patch and epoch"
    config["lr_schedule"] = "cosine to 0 over the epochs" if use.get("cosine_decay") else "constant"
    if (run / "config.json").is_file():
        old = json.loads((run / "config.json").read_text())
        diff = {k: (old.get(k), config.get(k)) for k in set(old) | set(config) if old.get(k) != config.get(k)}
        if diff:
            sys.exit(f"Refusing to resume {run}: settings differ from config.json: {diff}")
    else:
        write_json(run / "config.json", config)

    env = environment(device)
    sessions = json.loads((run / "sessions.json").read_text()) if (run / "sessions.json").is_file() else []
    if sessions and sessions[0]["gpu"] != env["gpu"]:
        sys.exit(f"Refusing to resume on {env['gpu']}: this run started on {sessions[0]['gpu']}, "
                 "and training time must come from one GPU type.")
    if sessions and sessions[0]["code_sha256"] != env["code_sha256"]:
        print("WARNING: the code differs from the first session of this run. See sessions.json.")
    print(f"Run {run}\n{env['gpu']}, Python {env['python']}, PyTorch {env['torch']}, commit {env['git_commit'][:10]}")

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    # ---- data, test set excluded until the end
    t0 = time.perf_counter()
    train_rows, val_rows = split_rows("train"), split_rows("val")
    x_tr, y_tr = load_split(data_dir, train_rows)
    x_va, y_va = load_split(data_dir, val_rows, channels=x_tr.shape[1])
    channels = x_tr.shape[1]
    mean = std = None
    if use.get("standardize"):
        mean, std = channel_stats(x_tr)
        standardize(x_tr, mean, std)
        standardize(x_va, mean, std)
    data_dev = torch.device("cpu") if args.data_on_cpu else device
    X_tr, Y_tr = torch.from_numpy(x_tr).to(data_dev), torch.from_numpy(y_tr).to(data_dev)
    X_va = torch.from_numpy(x_va).to(data_dev)
    del x_tr, x_va
    load_s = time.perf_counter() - t0
    print(f"Loaded {len(train_rows)} train and {len(val_rows)} val cubes, {len(Y_tr)} and {len(y_va)} "
          f"patches, {channels} channels, in {load_s:.1f} s. "
          f"Train values {float(X_tr.min()):.4f} to {float(X_tr.max()):.4f}, variant {args.variant}.")

    # ---- model, optimizer, resume
    torch.manual_seed(args.seed)
    model = MDAlexNet(channels, N_CLASSES, config["dropout"],
                      batch_norm=use.get("batch_norm", False)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=config["lr"], betas=tuple(config["betas"]),
                           eps=config["eps"], weight_decay=config["weight_decay"])
    state = {"epoch": 0, "history": [], "best_f1": -1.0, "best_epoch": 0, "best_state": None}
    if (run / "ckpt.pt").is_file():
        ck = torch.load(run / "ckpt.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        torch.set_rng_state(ck["rng_cpu"])
        if device.type == "cuda" and ck["rng_cuda"] is not None:
            torch.cuda.set_rng_state_all(ck["rng_cuda"])
        state = {k: ck[k] for k in state}
        print(f"Resumed after epoch {state['epoch']}, best so far epoch {state['best_epoch']} "
              f"with val cube macro F1 {state['best_f1']:.4f}")
    env.update({"first_epoch": state["epoch"] + 1, "data_load_s": load_s})
    sessions.append(env)
    write_json(run / "sessions.json", sessions)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    def checkpoint():
        save_torch(run / "ckpt.pt", {
            "model": model.state_dict(), "optimizer": opt.state_dict(),
            "rng_cpu": torch.get_rng_state(),
            "rng_cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
            **state})
        write_atomic(run / "history.csv", pd.DataFrame(state["history"]).to_csv(index=False).encode())
        sessions[-1]["last_epoch"] = state["epoch"]
        if device.type == "cuda":
            sessions[-1]["peak_gpu_gb"] = torch.cuda.max_memory_allocated() / 1e9
        write_json(run / "sessions.json", sessions)

    bs = config["batch_size"]
    n = len(Y_tr)
    for epoch in range(state["epoch"] + 1, epochs + 1):
        perm = torch.from_numpy(np.random.default_rng([args.seed, epoch]).permutation(n)).to(data_dev)
        model.train()
        if use.get("augment"):          # one draw per sample, from the seed and epoch so a resume repeats it
            forms = torch.from_numpy(np.random.default_rng([args.seed, epoch, 1]).integers(0, 8, n)).to(device)
        if use.get("cosine_decay"):
            for g in opt.param_groups:
                g["lr"] = config["lr"] * 0.5 * (1 + math.cos(math.pi * (epoch - 1) / epochs))
        sync(device)
        t0 = time.perf_counter()
        loss_sum, correct = 0.0, 0
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            xb, yb = X_tr[idx].to(device, non_blocking=True), Y_tr[idx].to(device, non_blocking=True)
            if use.get("augment"):
                xb = augment(xb, forms[i:i + bs])
            logits = model(xb)
            loss = F.cross_entropy(logits, yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            loss_sum += loss.item() * len(yb)
            correct += (logits.argmax(1) == yb).sum().item()
        sync(device)
        train_s = time.perf_counter() - t0

        t0 = time.perf_counter()
        val = score(predict(model, X_va.to(device) if args.data_on_cpu else X_va), y_va)
        eval_s = time.perf_counter() - t0

        row = {"epoch": epoch, "lr": opt.param_groups[0]["lr"], "train_loss": loss_sum / n, "train_patch_acc": correct / n,
               **{f"val_{k}": v for k, v in val.items()}, "train_s": train_s, "eval_s": eval_s}
        state["history"].append(row)
        if val["cube_macro_f1"] > state["best_f1"]:
            state.update(best_f1=val["cube_macro_f1"], best_epoch=epoch,
                         best_state={k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
        state["epoch"] = epoch
        print(f"epoch {epoch:4d}  train loss {row['train_loss']:.4f} acc {row['train_patch_acc']:.3f}  "
              f"val loss {val['loss']:.4f} patch acc {val['patch_acc']:.3f} cube acc {val['cube_acc']:.3f} "
              f"cube F1 {val['cube_macro_f1']:.3f}  {train_s:.1f}+{eval_s:.1f} s", flush=True)
        if epoch % args.ckpt_every == 0 or epoch == epochs:
            checkpoint()

    # ---- end of training
    hist = pd.DataFrame(state["history"])
    timing = {"train_s_total": float(hist.train_s.sum()), "train_s_per_epoch": float(hist.train_s.mean()),
              "eval_s_per_epoch": float(hist.eval_s.mean()), "n_sessions": len(sessions),
              "peak_gpu_gb": max(s.get("peak_gpu_gb", 0.0) for s in sessions)}
    # training accuracy of the last epoch's model with dropout off, and the steadier validation score
    train_final = score(predict(model, X_tr.to(device) if args.data_on_cpu else X_tr), y_tr)
    model.load_state_dict(state["best_state"])
    save_torch(run / "best_model.pt", state["best_state"])
    val_probs = predict(model, X_va.to(device) if args.data_on_cpu else X_va)
    result = {"finished": now(), "config": config, "parameters": n_parameters(model), "channels": channels,
              "best_epoch": state["best_epoch"], "val": score(val_probs, y_va), "timing": timing,
              "train_last_epoch": train_final,
              "val_cube_macro_f1_median_last20": float(hist.val_cube_macro_f1.tail(20).median()),
              "environment_first_session": sessions[0]}
    preds = {"val_probs": val_probs.astype(np.float32), "val_cubes": val_rows.Cube_ID.to_numpy(str),
             "val_labels": y_va[::N_PATCHES]}
    if mean is not None:
        preds.update(channel_mean=mean, channel_std=std)

    if not trial and not args.tune:
        del X_tr, Y_tr
        test_rows = split_rows("test")
        x_te, y_te = load_split(data_dir, test_rows, channels=channels)
        if mean is not None:
            standardize(x_te, mean, std)
        test_probs = predict(model, torch.from_numpy(x_te).to(device))
        result["test"] = score(test_probs, y_te)
        preds.update(test_probs=test_probs.astype(np.float32), test_cubes=test_rows.Cube_ID.to_numpy(str),
                     test_labels=y_te[::N_PATCHES])

    buf = io.BytesIO()
    np.savez(buf, **preds)
    write_atomic(run / "predictions.npz", buf.getvalue())
    write_json(run / "result.json", result)            # last: marks the run as finished
    (run / "ckpt.pt").unlink(missing_ok=True)
    print(f"\nFinished. Best epoch {state['best_epoch']}, val cube macro F1 {result['val']['cube_macro_f1']:.4f}.")
    if "test" in result:
        t = result["test"]
        print(f"Test: patch acc {t['patch_acc']:.4f}, patch macro F1 {t['patch_macro_f1']:.4f}, "
              f"cube acc {t['cube_acc']:.4f}, cube macro F1 {t['cube_macro_f1']:.4f}")
    print(f"Training time {timing['train_s_total']:.1f} s over {len(hist)} epochs, {timing['n_sessions']} session(s).")


if __name__ == "__main__":
    main()
