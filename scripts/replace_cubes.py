"""Replace cubes that were recorded with a different exposure by cubes recorded at 35.2 ms.

Reads data/replacement_plan.csv, which lists for each old cube the new cube, its split and its source files.

Run from the repository root, on the machine that holds the data:
    python scripts/replace_cubes.py            # dry run, changes nothing
    python scripts/replace_cubes.py --apply    # copy, move, update the master and split files

What --apply does, in this order:
  1. Backs up HSI_DATASET_master.csv and split_70_15_15.csv once, as *_before_replace.csv.
  2. Copies each new cube into data/<split>/<Cube_ID>/ through a .part file, checks size and the
     SHA-256 of the first and last 8 MB, then renames. Sources are only read.
  3. Moves each old folder into data/replaced/. Nothing is deleted.
  4. Writes the master with the old rows removed and the new rows added, still 512 rows.
  5. Updates the split file and writes data/HSI_DATASET_replaced.csv, the record of what was swapped.
Safe to run again after an interruption: finished copies are detected by size and skipped.
"""
import argparse
import hashlib
import os
import re
import shutil
import sys
import time
from pathlib import Path

import pandas as pd

EXPECTED = 1_336_934_400
EDGE = 8 * 1024 * 1024
CHUNK = 16 * 1024 * 1024
RESERVE_GB = 20
STAGE_NAMES = {1: "Breaker", 2: "1/4 ripe", 3: "1/2 ripe", 4: "3/4 ripe", 5: "Fully ripe", 6: "Overripe"}

ap = argparse.ArgumentParser()
ap.add_argument("--apply", action="store_true")
ap.add_argument("--expected-size", type=int, default=EXPECTED, help="for tests only")
ap.add_argument("--reserve-gb", type=float, default=RESERVE_GB, help="free space to leave untouched")
ap.add_argument("--root", default=None, help="repository root, default: found from the current folder")
args = ap.parse_args()

here = Path(args.root).resolve() if args.root else Path.cwd()
ROOT = next(p for p in [here, *here.parents] if (p / "configs/roi.json").is_file())
DATA = ROOT / "data"
MASTER, SPLIT = DATA / "HSI_DATASET_master.csv", DATA / "split_70_15_15.csv"
PLAN, RECORD = DATA / "replacement_plan.csv", DATA / "HSI_DATASET_replaced.csv"
OLD_HOME = DATA / "replaced"


def edge_hash(path):
    size = os.path.getsize(path)
    h = hashlib.sha256()
    with open(path, "rb") as f:
        if size <= 2 * EDGE:
            h.update(f.read())
        else:
            h.update(f.read(EDGE))
            f.seek(size - EDGE)
            h.update(f.read(EDGE))
    return h.hexdigest()


def write_csv(df, path):
    tmp = Path(str(path) + ".tmp")
    df.to_csv(tmp, index=False, encoding="utf-8")
    for _ in range(6):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(1)
    sys.exit(f"Could not write {path}. Close it in Excel or VS Code and run again.")


def hdr_fields(hdr):
    text = Path(hdr).read_text(encoding="latin-1")

    def get(key):
        m = re.search(rf"^\s*{key}\s*=\s*(.+?)\s*$", text, re.M | re.I)
        return m.group(1) if m else ""
    wl = re.search(r"^wavelength\s*=\s*\{([^}]*)\}", text, re.M | re.I | re.S)
    waves = [float(v) for v in wl.group(1).replace("\n", " ").split(",") if v.strip()] if wl else []
    return {"Lines": get("lines"), "Samples": get("samples"), "Bands": get("bands"),
            "Data_type": get("data type"), "Interleave": get("interleave"), "Byte_order": get("byte order"),
            "Header_offset": get("header offset"),
            "Wavelength_min_nm": min(waves) if waves else "", "Wavelength_max_nm": max(waves) if waves else "",
            "N_wavelengths": len(waves), "Integration_time_ms": get("integration time"),
            "Acquired_utc": get("acquisition time")}


master = pd.read_csv(MASTER)
split = pd.read_csv(SPLIT)
plan = pd.read_csv(PLAN)
problems = []

# ---- checks before anything changes ----
before = master.groupby("Label_6Class").size().to_dict()
old_ids, new_ids = set(plan.Old_Cube_ID), set(plan.New_Cube_ID)
if len(old_ids) != len(plan) or len(new_ids) != len(plan):
    problems.append("duplicate Cube_ID in the plan")
for _, r in plan.iterrows():
    row = master[master.Cube_ID == r.Old_Cube_ID]
    if len(row) != 1:
        problems.append(f"{r.Old_Cube_ID}: not exactly one row in the master")
        continue
    row = row.iloc[0]
    if int(row.Label_6Class) != int(r.Label_6Class):
        problems.append(f"{r.Old_Cube_ID}: stage differs from {r.New_Cube_ID}")
    if not ((DATA / row.Split / r.Old_Cube_ID).is_dir() or (OLD_HOME / r.Old_Cube_ID).is_dir()):
        problems.append(f"{r.Old_Cube_ID}: folder not found in data/{row.Split} or data/replaced")
    if r.New_Cube_ID in set(master.Cube_ID):
        problems.append(f"{r.New_Cube_ID}: already in the master")
    fruit_split = split[split.Sample_ID == r.New_Sample_ID].Split.unique()
    if len(fruit_split) != 1 or fruit_split[0] != r.New_Split:
        problems.append(f"{r.New_Cube_ID}: fruit {r.New_Sample_ID} is in {list(fruit_split)}, plan says {r.New_Split}")
    for col in ("Source_hdr", "Source_raw"):
        if not os.path.isfile(r[col]):
            problems.append(f"{r.New_Cube_ID}: missing {r[col]}")
    if os.path.isfile(r.Source_raw) and os.path.getsize(r.Source_raw) != args.expected_size:
        problems.append(f"{r.New_Cube_ID}: source size {os.path.getsize(r.Source_raw)}")
    target = DATA / r.New_Split / r.New_Cube_ID
    done = (target / f"{r.New_Cube_ID}.raw").is_file() and (target / f"{r.New_Cube_ID}.hdr").is_file()
    if target.exists() and not done:
        problems.append(f"{target} exists but is incomplete; remove it by hand and run again")
free = shutil.disk_usage(DATA).free
need = sum(os.path.getsize(r.Source_raw) for _, r in plan.iterrows() if os.path.isfile(r.Source_raw))
if need + args.reserve_gb * 1e9 > free:
    problems.append(f"not enough free space: need {need / 1e9:.0f} GB plus {args.reserve_gb:.0f} GB reserve, have {free / 1e9:.0f} GB")

new_master = master[~master.Cube_ID.isin(old_ids)]
after = pd.concat([new_master.Label_6Class, plan.Label_6Class]).value_counts().sort_index().to_dict()
if before != after:
    problems.append(f"class counts change: {before} -> {after}")
if len(new_master) + len(plan) != len(master):
    problems.append("row count would change")

print(f"Plan: {len(plan)} cubes to replace. Free space {free / 1e9:.0f} GB, need {need / 1e9:.0f} GB.")
print(plan[["Old_Cube_ID", "Stage", "New_Cube_ID", "New_Split", "Integration_ms"]].to_string(index=False))
print("Class counts before and after:", before, after)
if problems:
    print("\nPROBLEMS, nothing was changed:")
    for p in problems:
        print("  -", p)
    sys.exit(1)
print("\nAll checks passed.")
if not args.apply:
    sys.exit("Dry run only. Add --apply to copy and update.")

# ---- backups ----
for src in (MASTER, SPLIT):
    bak = src.with_name(src.stem + "_before_replace.csv")
    if not bak.exists():
        shutil.copy2(src, bak)

# ---- copy ----
for i, (_, r) in enumerate(plan.iterrows(), 1):
    target = DATA / r.New_Split / r.New_Cube_ID
    raw, hdr = target / f"{r.New_Cube_ID}.raw", target / f"{r.New_Cube_ID}.hdr"
    if raw.is_file() and hdr.is_file() and raw.stat().st_size == os.path.getsize(r.Source_raw):
        print(f"[{i}/{len(plan)}] {r.New_Cube_ID} already present")
        continue
    target.mkdir(parents=True, exist_ok=True)
    shutil.copy2(r.Source_hdr, hdr)
    part = Path(str(raw) + ".part")
    t0 = time.time()
    with open(r.Source_raw, "rb") as fi, open(part, "wb") as fo:
        while chunk := fi.read(CHUNK):
            fo.write(chunk)
        fo.flush()
        os.fsync(fo.fileno())
    if part.stat().st_size != os.path.getsize(r.Source_raw) or edge_hash(r.Source_raw) != edge_hash(part):
        part.unlink()
        sys.exit(f"{r.New_Cube_ID}: copy failed the size or checksum check. Nothing else was changed.")
    shutil.copystat(r.Source_raw, part)
    os.replace(part, raw)
    print(f"[{i}/{len(plan)}] {r.New_Cube_ID} copied, {time.time() - t0:.0f} s")

# ---- move old folders aside ----
OLD_HOME.mkdir(exist_ok=True)
old_rows = master[master.Cube_ID.isin(old_ids)].set_index("Cube_ID")
for cube, row in old_rows.iterrows():
    src, dst = DATA / row.Split / cube, OLD_HOME / cube
    if src.is_dir() and not dst.exists():
        os.rename(src, dst)
    elif not dst.is_dir():
        sys.exit(f"Could not move {src}")

# ---- master ----
rows = []
for _, r in plan.iterrows():
    base = f"{r.New_Split}/{r.New_Cube_ID}/{r.New_Cube_ID}"
    row = {"Cube_ID": r.New_Cube_ID, "Sample_ID": int(r.New_Sample_ID), "Day": int(r.New_Day), "Side": int(r.New_Side),
           "Label_6Class": int(r.Label_6Class), "Stage": f"MS{int(r.Label_6Class)}",
           "Stage_name": STAGE_NAMES[int(r.Label_6Class)], "Hdr_path": base + ".hdr", "Raw_path": base + ".raw",
           "Raw_bytes": os.path.getsize(DATA / (base + ".raw")), **hdr_fields(DATA / (base + ".hdr")),
           "Origin": "replacement", "Original_folder": "", "Source_raw": r.Source_raw, "Verified": "edges",
           "Split": r.New_Split}
    rows.append(row)
merged = pd.concat([new_master, pd.DataFrame(rows)[list(master.columns)]], ignore_index=True)
merged = merged.sort_values("Cube_ID").reset_index(drop=True)
write_csv(merged, MASTER)

# ---- split file ----
sp_new = pd.concat([split[~split.Cube_ID.isin(old_ids)],
                    plan.rename(columns={"New_Cube_ID": "Cube_ID", "New_Sample_ID": "Sample_ID", "New_Split": "Split"})[["Cube_ID", "Sample_ID", "Split"]]],
                   ignore_index=True)
write_csv(sp_new[list(split.columns)].sort_values("Cube_ID").reset_index(drop=True), SPLIT)

# ---- record of what was swapped ----
rec = plan.copy()
rec["Old_Integration_ms"] = rec.Old_Cube_ID.map(old_rows.Integration_time_ms)
rec["Old_Folder_Now"] = "data/replaced/" + rec.Old_Cube_ID
rec["Reason"] = "integration time not 35.2 ms"
write_csv(rec, RECORD)

# ---- final check ----
chk = pd.read_csv(MASTER)
missing = [p for p in chk.Raw_path if not (DATA / p).is_file()]
ok = (len(chk) == len(master) and chk.Cube_ID.is_unique and not missing
      and chk.groupby("Sample_ID").Split.nunique().max() == 1
      and chk.groupby("Label_6Class").size().to_dict() == before)
print("\nFinal check:", "OK" if ok else "FAILED", "| rows", len(chk), "| missing files", len(missing),
      "| integration times", sorted(chk.Integration_time_ms.round(1).unique()))
print("Next: encode the new cubes, then rebuild the summary tables without the replaced cubes.")
