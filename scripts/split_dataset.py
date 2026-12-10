"""Split cubes 70/15/15 by fruit and move their folders into data/train, data/val, data/test.

Run from the repository root:
    python scripts/split_dataset.py            # preview only
    python scripts/split_dataset.py --apply    # move folders and update the master CSV
"""
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SPLITS = {"train": 0.70, "val": 0.15, "test": 0.15}
SEED, TRIES = 42, 20000
APPLY = "--apply" in sys.argv

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "configs/roi.json").is_file())
DATA = ROOT / "data"
MASTER = DATA / "HSI_DATASET_master.csv"
MAPPING = DATA / "split_70_15_15.csv"


def make_split(df):
    """Of many random fruit-level splits, keep the one with the best class balance."""
    counts = pd.crosstab(df.Sample_ID, df.Label_6Class)
    fruits, table = counts.index.to_numpy(), counts.to_numpy()
    n_train = round(len(fruits) * SPLITS["train"])
    n_val = round(len(fruits) * SPLITS["val"])
    ratios = np.array(list(SPLITS.values()))[:, None]
    rng = np.random.default_rng(SEED)
    best, best_error = None, np.inf
    for _ in range(TRIES):
        parts = np.split(rng.permutation(len(fruits)), [n_train, n_train + n_val])
        share = np.stack([table[i].sum(axis=0) for i in parts]) / table.sum(axis=0)
        error = (np.abs(share - ratios) / ratios).sum()
        if error < best_error:
            best, best_error = parts, error
    name = {fruits[i]: split for split, idx in zip(SPLITS, best) for i in idx}
    return pd.DataFrame({"Cube_ID": df.Cube_ID, "Sample_ID": df.Sample_ID,
                         "Split": df.Sample_ID.map(name)})


df = pd.read_csv(MASTER)

if MAPPING.exists():
    mapping = pd.read_csv(MAPPING)
    print(f"Reusing the existing split in {MAPPING.name}")
else:
    mapping = make_split(df)
split = df.Cube_ID.map(mapping.set_index("Cube_ID").Split)
assert split.notna().all(), "some cubes are missing from the split file"
assert split.groupby(df.Sample_ID).nunique().max() == 1, "a fruit is in more than one split"

print("\nCubes per class and split:")
print(pd.crosstab(df.Stage, split, margins=True)[[*SPLITS, "All"]].to_string())
print("\nFruits per split:")
print(df.groupby(split).Sample_ID.nunique().reindex(list(SPLITS)).to_string())

# Check every folder before moving any
moves, problems = [], []
for cube, part in zip(df.Cube_ID, split):
    source, target = DATA / cube, DATA / part / cube
    if source.is_dir() and not target.exists():
        moves.append((source, target))
    elif not (target.is_dir() and not source.exists()):
        problems.append(f"{cube}: expected exactly one of {source} or {target}")
if problems:
    sys.exit("Nothing was moved.\n" + "\n".join(problems[:10]))

print(f"\n{len(moves)} folders to move, {len(df) - len(moves)} already in place.")
if not APPLY:
    sys.exit("Preview only. Nothing was changed. Add --apply to move the folders.")

backup = DATA / "HSI_DATASET_master_before_split.csv"
if not backup.exists():
    shutil.copy2(MASTER, backup)
mapping.to_csv(MAPPING, index=False)

for source, target in moves:
    target.parent.mkdir(exist_ok=True)
    source.rename(target)

df["Split"] = split
for column in ["Hdr_path", "Raw_path"]:
    df[column] = [f"{part}/{cube}/{Path(old).name}" for part, cube, old in zip(split, df.Cube_ID, df[column])]
missing = [p for column in ["Hdr_path", "Raw_path"] for p in df[column] if not (DATA / p).is_file()]
assert not missing, f"files not found after moving: {missing[:5]}"
df.to_csv(MASTER, index=False)
print(f"Moved {len(moves)} folders. Updated {MASTER.name}. All {len(df)} cubes found.")
