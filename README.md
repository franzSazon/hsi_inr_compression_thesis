# Assessing Implicit Neural Representation-Based Compression as a Pre-Processing Framework for Hyperspectral Deep Learning

Undergraduate thesis - BS Data Science, University of the Philippines Mindanao (CSM).
Author: Franz Jerick T. Sazon

## Layout
| Path | What |
|---|---|
| `thesis/` | LaTeX source (`main.tex` is the root) |
| `thesis/chapters/` | one file per chapter |
| `thesis/refs.bib` | bibliography (BibTeX + natbib) |
| `thesis/figures/` | figures, named as in `\figureslot{...}` calls (see `preamble.tex`) |
| `src/` `notebooks/` `configs/` | code for cleaning, INR compression, AlexNet (coming) |
| `data/` | datasets - git-ignored |

## Build the thesis
```bash
cd thesis
latexmk -pdf main.tex      # output: thesis/build/main.pdf
latexmk -C                 # clean
```
Or open the folder in VS Code (WSL) with LaTeX Workshop; it builds on save.

## One-time WSL setup
```bash
sudo apt update
sudo apt install -y latexmk texlive-latex-extra texlive-science texlive-bibtex-extra texlive-fonts-recommended
```
