# Papaya dataset

This folder holds the index of the hyperspectral dataset and the split used in the study. The images themselves are not in this repository. The word cube is used here for one hyperspectral image, since it has two spatial dimensions and one spectral dimension.

| Item | Value |
|---|---|
| Cubes | 512 |
| Fruits | 109 |
| Classes | Six maturity stages, MS1 to MS6 |
| Cube size | 1088 lines x 2048 samples x 150 bands |
| Spectral range | 470 to 900 nm |
| Total size | About 684 GB |

## Source

The cubes come from the papaya dataset of Garillos-Manliguez and Chiang (2021), *Sensors*, 21(4), 1288, https://doi.org/10.3390/s21041288. They were recorded with an Imec SNAPSCAN VNIR camera. The copy used here came from the original files of the thesis adviser, who is the first author of that paper, and not from a public release.

## Selection

The cubes were chosen so that the number per stage matches Table 1 of the paper. The list of cubes used in the paper was not available, so this is a matched selection and not a confirmed copy of the same set. Cubes with conflicting labels or conflicting file versions were not added.

| `Origin` | Cubes | Meaning |
|---|---:|---|
| `original_78` | 64 | Kept from an earlier set of 78 cubes |
| `added` | 434 | Added to reach the class counts of the paper |
| `replacement` | 14 | Cubes of the same stages that replaced the other 14 cubes of the earlier set |

## Split

The cubes are split 70/15/15 by fruit, with seed 42. No fruit appears in more than one set.

| Set | Fruits | Cubes | MS1 | MS2 | MS3 | MS4 | MS5 | MS6 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `train` | 75 | 356 | 45 | 54 | 60 | 54 | 67 | 76 |
| `val` | 17 | 78 | 10 | 10 | 14 | 12 | 19 | 13 |
| `test` | 17 | 78 | 9 | 10 | 14 | 14 | 15 | 16 |
| Total | 109 | 512 | 64 | 74 | 88 | 80 | 101 | 105 |

The same fruit was scanned on several days and sides, and 75 fruits have cubes in more than one stage. Any new split should therefore use `Sample_ID`. A split by cube or by patch would place the same fruit in both the training and test sets.

## Files and folders

Only the first three files are in the repository. The cube folders show where the code expects the data.

```
data/
  README.md
  HSI_DATASET_master.csv      index of the 512 cubes
  split_70_15_15.csv          set of each cube, same as the Split column of the index
  train/
    pap006_d3_s1/
      pap006_d3_s1.hdr
      pap006_d3_s1.raw
    ...
  val/
  test/
```

Cube names follow `pap<fruit>_d<day>_s<side>`:

- `pap006` is the fruit, from the `Sample_ID` column. The numbers are not continuous.
- `d3` is the measurement day, which is 1, 3, 5 or 7. Day 1 is the first measurement.
- `s1` is the scanned side of the fruit, from 1 to 4.

Each cube is a pair of ENVI files in float32, with BSQ interleave and byte order 0. Each `.raw` file has 1,336,934,400 bytes.

## Columns of the index

`HSI_DATASET_master.csv` has one row per cube. It can be read from the repository folder with `pd.read_csv("data/HSI_DATASET_master.csv")`.

| Column | Meaning |
|---|---|
| `Cube_ID` | Name of the cube, same as its folder and files |
| `Sample_ID` | Number of the fruit |
| `Day`, `Side` | Measurement day and scanned side |
| `Label_6Class` | Maturity stage as a number from 1 to 6 |
| `Stage` | The same stage written as `MS1` to `MS6` |
| `Stage_name` | Breaker, 1/4 ripe, 1/2 ripe, 3/4 ripe, Fully ripe or Overripe |
| `Hdr_path`, `Raw_path` | Paths of the two files, starting from `data/` |
| `Raw_bytes` | Size of the `.raw` file |
| `Lines`, `Samples`, `Bands` | Shape of the cube |
| `Data_type`, `Interleave`, `Byte_order`, `Header_offset` | ENVI header fields, where data type 4 is float32 |
| `Wavelength_min_nm`, `Wavelength_max_nm`, `N_wavelengths` | Spectral range and number of bands |
| `Integration_time_ms`, `Acquired_utc` | Acquisition fields from the header |
| `Origin` | `original_78`, `added` or `replacement`, as described under Selection |
| `Original_folder` | Earlier folder name of the 64 `original_78` cubes |
| `Source_raw` | Path of the source file on the adviser's drives, for the `added` and `replacement` cubes |
| `Verified` | How the copy was checked. `edges` means the file size and the SHA-256 of the first and last 8 MB, `size` means the file size only, and `exists` means that the file was present |
| `Split` | `train`, `val` or `test` |

A label belongs to a fruit on a given day, so all sides scanned on that day have the same label.

## Access

The cubes are not included because of their size and because they are not public. They should not be added to the repository. The rules `data/*`, `*.hdr` and `*.raw` in `.gitignore` keep them out.
