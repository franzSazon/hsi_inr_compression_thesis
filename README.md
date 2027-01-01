# Assessing Implicit Neural Representation-Based Compression as a Pre-Processing Framework for Hyperspectral Deep Learning

**Franz Jerick T. Sazon**<br>
BS Data Science, University of the Philippines Mindanao<br>
Adviser: Cinmayii A. Garillos-Manliguez, Ph.D.

Undergraduate thesis in progress. This repository holds the code, the saved results, an interactive app and the LaTeX source of the manuscript.

[Abstract](#abstract) · [Method](#method) · [Results](#results) · [Limitations](#limitations) · [App](#interactive-app) · [Repository](#repository) · [Running the code](#running-the-code) · [References](#references)

## Abstract

A hyperspectral image records many narrow bands of light for every pixel, which makes it large to store and difficult to use in deep learning. This study stores each image as the weights of a small neural network, called a SIREN, and tests whether the decoded images can still be used to classify the maturity of papaya fruits. The data are 512 images of 109 fruits in six maturity stages, and PCA and JPEG are used for comparison. SIREN reduced each image region from 629 MB to 49 KB. Classifiers trained on SIREN patches had a mean macro F1-score of 0.724, against 0.722 for the original patches, and the difference was not significant. However, the score fell to 0.497 when classifiers trained on the original patches were given SIREN patches. In this study, SIREN patches were therefore usable when the classifier was also trained on them, but not as a direct replacement for the original data.

## Method

![Diagram of the SIREN, from a pixel position to 150 band values](thesis/figures/figure4_siren_architecture.png)

**Figure 1.** The SIREN takes the position of a pixel and gives its 150 band values. One network is trained for each image, and its weights are stored in place of the image.

1. **Data.** A region of 1024 x 1024 pixels with 150 bands, from 470 to 900 nm, is taken from each image. The images are split 70/15/15 by fruit, so no fruit appears in more than one set.
2. **Compression.** Each SIREN has 24,484 weights, which are stored as 16-bit numbers. PCA keeps 29 components, which hold 99% of the variance of the training images. JPEG stores each band as its own image, at a quality chosen to match the mean PSNR of SIREN.
3. **Reconstruction quality.** The decoded images are compared with the originals using PSNR, SSIM and SAM.
4. **Classification.** An AlexNet classifier is trained on nine patches of 32 x 32 pixels from each image. The same settings are used for all four datasets, with ten random seeds each.
5. **Cross test.** The classifiers trained on the original patches are also tested on the patches from each compression method, with no further training.

## Results

| | Original | SIREN | PCA | JPEG |
|---|---:|---:|---:|---:|
| Stored size per image, MB | 629.1 | 0.049 | 121.6 | 2.66 |
| Compression ratio | 1 | 12,848 | 5.2 | 246 |
| PSNR, dB | n/a | 30.01 | 35.89 | 30.00 |
| SSIM | n/a | 0.670 | 0.903 | 0.685 |
| SAM, rad | n/a | 0.088 | 0.048 | 0.088 |
| Encoding time per image, s | n/a | 80.6 | 0.019 | 0.84 |
| Macro F1, trained on the same version | 0.722 ± 0.034 | 0.724 ± 0.031 | 0.765 ± 0.032 | 0.709 ± 0.034 |
| Macro F1, trained on the original | 0.722 ± 0.034 | 0.497 ± 0.031 | 0.689 ± 0.039 | 0.582 ± 0.056 |

Size, quality and time are means over 512 images. Macro F1 is the mean ± standard deviation of ten seeds on 78 test images. Compression ratios are against 32-bit values. In the last row, the PCA images are rebuilt from the 29 components to 150 bands. PCA also needed one fit of 24.1 minutes for the whole dataset. SIREN and PCA ran on a GPU, while JPEG ran on one processor core.

![Macro F1-scores of classifiers trained on the same version and on the original patches](thesis/figures/figure13_cross_test.png)

**Figure 2.** Macro F1-scores of the two kinds of classifiers. Filled points were trained on the same version of the data, and open points were trained on the original patches, which the figure calls Raw. The bars show one standard deviation.

- **Storage.** SIREN had the smallest stored size. JPEG had nearly the same PSNR but took about 54 times the storage.
- **Classification.** The Friedman test found a difference among the four datasets, with p = 0.021. In the pairwise tests with Holm correction, only PCA and JPEG differed, with p = 0.023. No significant difference was found between SIREN and the other datasets, which does not prove that they are equal.
- **Cross test.** SIREN had the largest drop, from 0.722 to 0.497. A classifier that was already trained on original images should not be applied directly to SIREN images.

## Limitations

- The study used one dataset, one classifier and one split with 17 test fruits. The spread over seeds does not show how the scores would change with other fruits.
- SIREN keeps the shape of the spectra better than the fine spatial detail, which it smooths.
- SIREN was the slowest method to encode, because a new network is trained for every image.
- Decoded SIREN patches keep all 150 bands, so the method saves storage but does not make the classifier smaller.
- The methods were not matched on stored size, so the scores do not rank them at equal storage.

## Interactive app

The Streamlit app decodes the images from their stored weights, compares the methods side by side and shows the classification results for every test image. It does not need a GPU or the full dataset.

```powershell
git clone https://github.com/franzSazon/hsi_inr_compression_thesis.git
cd hsi_inr_compression_thesis
python -m pip install -r app/requirements.txt
streamlit run app/streamlit_app.py
```

## Repository

| Folder | Contents |
|---|---|
| [`src/`](src) | SIREN, AlexNet classifier, JPEG coding, data loading and quality scores |
| [`scripts/`](scripts) | Long runs and checks: encoding, patch datasets, training and the statistical test |
| [`notebooks/`](notebooks) | The experiments in order, with their checks and figures |
| [`results/`](results) | Scores, settings, predictions and the SIREN weights of all 512 images |
| [`app/`](app) | Streamlit app |
| [`data/`](data) | Index of the dataset and the split, without the images |
| [`configs/`](configs) | Region and patch positions, library versions and hardware |
| [`thesis/`](thesis) | LaTeX source of the manuscript |

The notebooks follow the order of the study.

| Notebook | Step |
|---|---|
| [`00`](notebooks/00_environment_and_data_check.ipynb) | Check the environment and the data |
| [`01`](notebooks/01_siren_architecture_search.ipynb), [`01a`](notebooks/01a_range_and_form_checks.ipynb) | Search for the SIREN architecture |
| [`02`](notebooks/02_encode_siren.ipynb), [`02b`](notebooks/02b_monitor_and_inspect.ipynb) | Encode all images and inspect the results |
| [`03a`](notebooks/03a_raw_patches.ipynb), [`03b`](notebooks/03b_pca_patches.ipynb), [`03c`](notebooks/03c_jpeg_patches.ipynb) | Build the original, PCA and JPEG datasets |
| [`04a`](notebooks/04a_tune_raw.ipynb), [`04b`](notebooks/04b_classify.ipynb) | Compare training setups, then train the 40 classifiers |
| [`04c`](notebooks/04c_cross_test.ipynb), [`04d`](notebooks/04d_look_at_papayas.ipynb) | Run the cross test and look at single images |
| [`paper_tables_and_figures`](notebooks/paper_tables_and_figures.ipynb) | Make the tables and figures of the manuscript |

The long runs can be stopped and continued. Each run saves its settings beside its results, and the patch datasets can be checked against stored SHA-256 hashes.

## Running the code

**From this repository alone.** The app and the statistical test run on the saved results. The test needs pandas and SciPy, and it writes its output again to `results/04d_statistical_test`.

```powershell
python -m pip install pandas scipy
python scripts/statistical_test.py
```

**With the dataset.** The full images take about 684 GB and are not included, so the encoding and the building of the datasets cannot be repeated from this repository alone. The patch datasets and the trained classifiers are also not included. [`data/README.md`](data/README.md) describes the dataset and its index. The experiments used PyTorch on an NVIDIA GPU, and the library versions of the encoding computer are in [`configs/requirements-lock.txt`](configs/requirements-lock.txt).

**Manuscript.** With TeX Live installed:

```powershell
cd thesis
latexmk -r .latexmkrc -pdf main.tex
```

The PDF is written to `thesis/build/main.pdf`.

## References

- Garillos-Manliguez, C. A., and Chiang, J. Y. (2021). Multimodal deep learning and visible-light and hyperspectral imaging for fruit maturity estimation. *Sensors*, 21(4), 1288. https://doi.org/10.3390/s21041288. Source of the papaya dataset and the classifier.
- Rezasoltani, S., and Qureshi, F. Z. (2023). Hyperspectral image compression using implicit neural representation. https://arxiv.org/abs/2302.04129. Basis of the compression method.
- Sitzmann, V., Martel, J. N. P., Bergman, A. W., Lindell, D. B., and Wetzstein, G. (2020). Implicit neural representations with periodic activation functions. https://arxiv.org/abs/2006.09661. Source of the SIREN.
