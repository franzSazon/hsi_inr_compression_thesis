# data/

Raw and processed hyperspectral data live here but are **not tracked by Git**. The only tracked data files are this README and `HSI_DATASET_master.csv`, the index of the dataset.

## Origin

- Dataset: Papaya Fruit Maturity hyperspectral dataset, Garillos-Manliguez and Chiang (2021), *Sensors* 21(4):1288.
- Copy used here: obtained from the adviser's hard drive (the original acquisition files), not downloaded from a public release.
- Sensor: Imec SNAPSCAN VNIR, 150 bands, 470 to 900 nm.
- Selection: 512 cubes, chosen so that the class counts match Table 1 of the paper (MS1 to MS6 = 64 / 74 / 88 / 80 / 101 / 105). The paper's own list of cubes was not available, so this is a matched selection and not a verified reproduction of the paper's exact set.
- The 78 cubes of the earlier formal dataset were kept, and 434 cubes were added from the adviser's drive. Cubes with conflicting labels or conflicting file versions were left out.
- The cubes were copied only. The adviser's drive was not modified.

## Layout

```
data/
  README.md                 tracked
  HSI_DATASET_master.csv    tracked, index of all 512 cubes
  pap001_d1_s1/             one folder per cube, not tracked
    pap001_d1_s1.hdr
    pap001_d1_s1.raw
  pap001_d1_s2/
  ...
```

Folder and file names follow `pap<Sample_ID>_d<Day>_s<Side>`:

- `pap###`: the physical fruit (Sample_ID, 1 to 115, three digits).
- `d#`: measurement day. Day 1 is the baseline, then days 3, 5 and 7.
- `s#`: the side of the fruit that was scanned (1 to 4).

Each cube is an ENVI file pair: 1088 lines x 2048 samples x 150 bands, float32, BSQ interleave, byte order 0. Each `.raw` file is 1,336,934,400 bytes. All 512 cubes together are about 684 GB.

## Master CSV columns

`HSI_DATASET_master.csv` has one row per cube (512 rows, UTF-8, no BOM). Read it with `pd.read_csv("data/HSI_DATASET_master.csv")`.

| Column | Meaning |
|---|---|
| `Cube_ID` | Cube name, same as its folder and file stem |
| `Sample_ID` | Physical fruit. Use this to group splits |
| `Day` | Measurement day (1, 3, 5, 7) |
| `Side` | Scanned side (1 to 4) |
| `Label_6Class` | Maturity class, 1 to 6 |
| `Stage` | `MS1` to `MS6`, same as `Label_6Class` |
| `Stage_name` | Breaker, 1/4 ripe, 1/2 ripe, 3/4 ripe, Fully ripe, Overripe |
| `Hdr_path`, `Raw_path` | Paths relative to `data/` |
| `Raw_bytes` | Size of the `.raw` file |
| `Lines`, `Samples`, `Bands` | Cube shape from the header |
| `Data_type`, `Interleave`, `Byte_order`, `Header_offset` | ENVI header fields (data type 4 is float32) |
| `Wavelength_min_nm`, `Wavelength_max_nm`, `N_wavelengths` | Spectral range from the header |
| `Integration_time_ms`, `Acquired_utc` | Acquisition fields from the header |
| `Origin` | `original_78` (earlier formal dataset) or `added` |
| `Original_folder` | Old folder name for the 78 renamed cubes |
| `Source_raw` | Path on the adviser's drive for added cubes. Only meaningful on that drive |
| `Verified` | How the copy was checked: `edges`, `size` or `exists` |

Labels belong to a fruit on a given day, so every side scanned in one session has the same label. The 4-class scheme used in the adviser's older workbook is not MS1 to MS4 and is not included.

## Splitting

The same fruit appears on several days and sides, and 75 fruits have cubes in more than one stage. Split by `Sample_ID`, never by cube or patch, or fruit-level information leaks between train, validation and test sets.

## Where the data lives

The cubes exist only on the high computing unit (Windows), where all notebook and Python work runs. The home machine (WSL) is used for the LaTeX thesis and only has this README and the master CSV after a `git pull`. Do not `git add` the cube folders. The `.gitignore` rules `data/*`, `*.hdr` and `*.raw` keep them out.
