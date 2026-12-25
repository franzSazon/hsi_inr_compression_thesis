"""Checks a copy of the patch datasets against the hashes stored with them.

Usage: python scripts/verify_datasets.py <folder that holds raw, pca, jpeg_q01, jpeg_q17 and siren> [name ...]
Give one or more dataset names after the folder to check only those, for example: ... /content/data raw
For raw, pca and the JPEG points the record holds the SHA-256 of the patch array bytes.
For siren the manifest holds the SHA-256 of each file, patches and weights.
Reads only. Prints PASS or FAIL for each dataset.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

CHANNELS = {"raw": 150, "pca": 29, "jpeg_q01": 150, "jpeg_q17": 150}     # pca keeps 29 component scores
N_EXPECTED = 512


def check_records(folder, channels):
    problems, n = [], 0
    records = sorted((folder / "records").glob("*.json"))
    if len(records) != N_EXPECTED:
        problems.append(f"{len(records)} records, expected {N_EXPECTED}")
    for r in records:
        rec = json.loads(r.read_text(encoding="utf-8"))
        f = folder / "patches" / f"{r.stem}.npy"
        if not f.is_file():
            problems.append(f"missing {f.name}")
            continue
        with open(f, "rb") as fh:
            a = np.load(fh)
        if a.shape != (9, 32, 32, channels) or a.dtype != np.float32:
            problems.append(f"{f.name} has shape {a.shape} and dtype {a.dtype}")
        elif hashlib.sha256(a.tobytes()).hexdigest() != rec["patch_sha256"]:
            problems.append(f"{f.name} hash differs from its record")
        n += 1
    return n, problems


def check_manifest(folder):
    man = json.loads((folder / "manifest_sha256.json").read_text())
    problems = []
    for rel, want in man.items():
        f = folder / rel
        if not f.is_file():
            problems.append(f"missing {rel}")
            continue
        m = hashlib.sha256()
        with open(f, "rb") as fh:
            for b in iter(lambda: fh.read(1 << 24), b""):
                m.update(b)
        if m.hexdigest() != want:
            problems.append(f"{rel} hash differs from the manifest")
    return len(man), problems


ALL = ("raw", "pca", "jpeg_q01", "jpeg_q17", "siren")


def main(root, names=ALL):
    root = Path(root)
    ok = True
    for name in names:
        folder = root / name
        if not folder.is_dir():
            print(f"FAIL  {name}: folder not found at {folder}")
            ok = False
            continue
        n, problems = check_manifest(folder) if name == "siren" else check_records(folder, CHANNELS[name])
        unit = "files" if name == "siren" else "cubes"
        if problems:
            ok = False
            print(f"FAIL  {name}: {len(problems)} problems, first: {problems[:3]}")
        else:
            print(f"PASS  {name}: {n} {unit} match their stored hashes")
    print("\nALL CHECKED DATASETS VERIFIED" if ok else "\nSOME DATASETS FAILED, copy them again")
    return 0 if ok else 1


if __name__ == "__main__":
    if len(sys.argv) < 2 or any(n not in ALL for n in sys.argv[2:]):
        sys.exit(__doc__)
    sys.exit(main(sys.argv[1], sys.argv[2:] or ALL))
