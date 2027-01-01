"""Shared by all pages: paths, names, colors, and loading. Every score comes from the result files of the repository."""
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

# Set to False to leave out the two pages that show papaya images.
SHOW_PAPAYA_IMAGES = True

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
D3 = RESULTS / "03_datasets"
SAMPLES = ROOT / "app" / "samples"
REPO_URL = "https://github.com/franzSazon/hsi_inr_compression_thesis"

STAGES = ["MS1", "MS2", "MS3", "MS4", "MS5", "MS6"]
ARMS = {"raw": "Raw", "siren": "SIREN", "pca": "PCA", "jpeg_q17": "JPEG"}
VERSIONS = {"raw": "Raw", "siren": "SIREN", "pca": "PCA rebuilt", "jpeg_q17": "JPEG"}
COLORS = {"Raw": "#4d4d4d", "SIREN": "#257de0", "JPEG": "#00856b", "PCA": "#d95a16", "PCA rebuilt": "#d95a16"}      # as in the thesis figures
SHADES = ["#ffffff", "#84b9f3", "#0e3d7e"]
SEEDS = range(10)
N_BANDS, ROI_SIZE = 150, 1024
WAVELENGTHS = np.linspace(470, 900, N_BANDS)
RGB_BANDS = [int(np.abs(WAVELENGTHS - nm).argmin()) for nm in (640, 550, 470)]


def color_scale(names):
    names = list(names)
    return alt.Scale(domain=names, range=[COLORS[n] for n in names])


@st.cache_data
def read_csv(path):
    return pd.read_csv(ROOT / path)


@st.cache_data
def master():
    return pd.read_csv(ROOT / "data" / "HSI_DATASET_master.csv").set_index("Cube_ID")


@st.cache_data
def fidelity():
    """Mean size and quality over the 512 cubes, one row per compression method."""
    siren = read_csv("results/03_datasets/siren/encode_runs.csv")
    jpeg = read_csv("results/03_datasets/jpeg_q17/jpeg_runs.csv")
    pca = read_csv("results/03_datasets/pca/pca_runs.csv")
    size = {"SIREN": siren.weight_bytes, "JPEG": jpeg.total_bytes, "PCA": pca.roi_scores_bytes}
    rows = []
    for name, runs in (("SIREN", siren), ("JPEG", jpeg), ("PCA", pca)):
        rows.append({"Method": name, "Stored size, MB": size[name].mean() / 1e6, "Compression ratio": runs.compression_ratio.mean(),
                     "PSNR, dB": runs.psnr_db.mean(), "SSIM": runs.ssim.mean(), "SAM, rad": runs.sam_rad.mean()})
    return pd.DataFrame(rows).set_index("Method")


# ---------- page parts in the style of a paper ----------

STYLE = """<style>
.stMainBlockContainer {max-width: 1000px; padding-top: 5rem;}
.paper-head {text-align: center; border-bottom: 1px solid #d4d4d4; padding-bottom: 1.4rem; margin-bottom: 0.6rem; line-height: 1.55;}
.paper-head h1 {font-size: 2.1rem; font-weight: 600; line-height: 1.25; margin: 0 0 1.1rem; padding: 0; text-wrap: balance;}
.paper-head .name {font-size: 1.15rem;}
.paper-head a {color: #1f5f99;}
.paper-head .note {color: #595959;}
.caption {font-size: 0.95rem; line-height: 1.5; margin: 0;}
.scroll {overflow-x: auto;}
table.paper {border-collapse: collapse; width: 100%; font-size: 0.95rem; border-top: 2px solid #191919; border-bottom: 2px solid #191919; margin: 0.5rem 0;}
table.paper th, table.paper td {padding: 0.35rem 0.6rem; text-align: right; font-weight: 400; border: 0;}
table.paper thead th {border-bottom: 1px solid #191919; font-weight: 600;}
table.paper th:first-child, table.paper td:first-child {text-align: left;}
.patches {display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 1rem; text-align: center;}
.patches img {width: 100%; image-rendering: pixelated; display: block; margin-top: 0.3rem;}
@media (max-width: 640px) {.patches {grid-template-columns: repeat(2, minmax(0, 1fr));} .paper-head h1 {font-size: 1.5rem;} table.paper {font-size: 0.8rem;} table.paper th, table.paper td {padding: 0.3rem 0.25rem;}}
</style>"""


def page_head(title, text):
    """Centered title of a page, with one or two sentences on what the page shows."""
    st.html(f'<div class="paper-head"><h1>{title}</h1><div>{text}</div></div>')


def caption(label, text):
    """Numbered caption of a figure or table, for example caption("Figure 1", "...")."""
    st.html(f'<p class="caption"><b>{label}.</b> {text}</p>')


def paper_table(header, rows):
    """Table with horizontal rules only. The first column names the rows."""
    head = "".join(f"<th>{h}</th>" for h in header)
    body = "".join("<tr>" + "".join(f"<td>{v}</td>" for v in row) + "</tr>" for row in rows)
    st.html(f'<div class="scroll"><table class="paper"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>')


def per_cube(probs):
    return probs.reshape(-1, 9, len(STAGES)).mean(1)


@st.cache_data
def own_predictions():
    """Softmax output per cube of the classifiers trained on their own arm. Shape seed, cube, stage for each arm."""
    out = {}
    for arm in ARMS:
        files = [np.load(RESULTS / "04_classify" / arm / f"std_seed{s}" / "predictions.npz") for s in SEEDS]
        out[arm] = np.stack([per_cube(f["test_probs"].astype(np.float64)) for f in files])
    return out, [str(c) for c in files[0]["test_cubes"]], files[0]["test_labels"]


@st.cache_data
def cross_predictions():
    """The same for the ten Raw classifiers applied to every version of the test cubes."""
    z = np.load(RESULTS / "04c_cross_test" / "cross_probs.npz")
    out = {v: np.stack([per_cube(z[f"seed{s}_{v}"].astype(np.float64)) for s in SEEDS]) for v in VERSIONS}
    return out, [str(c) for c in z["cubes"]], z["labels"]


def confusion_chart(probs, labels):
    """Percent of the cubes of each true stage, all seeds together."""
    pred = probs.argmax(2)
    rows = []
    for i, true in enumerate(STAGES):
        share = np.bincount(pred[:, labels == i].ravel(), minlength=len(STAGES)) / pred[:, labels == i].size
        rows += [{"True stage": true, "Predicted stage": p, "Share": s, "Text": f"{100 * s:.0f}" if s else ""} for p, s in zip(STAGES, share)]
    base = alt.Chart(pd.DataFrame(rows)).encode(x=alt.X("Predicted stage:N", sort=STAGES, axis=alt.Axis(labelAngle=0, labelFlush=False)), y=alt.Y("True stage:N", sort=STAGES, axis=alt.Axis(labelFlush=False)))
    cells = base.mark_rect().encode(color=alt.Color("Share:Q", scale=alt.Scale(domain=[0, 1], range=SHADES, interpolate="rgb"), legend=None),
                                    tooltip=["True stage", "Predicted stage", alt.Tooltip("Share:Q", format=".0%")])
    text = base.mark_text(fontSize=13).encode(text="Text:N", color=alt.condition("datum.Share > 0.6", alt.value("white"), alt.value("#191919")))
    return (cells + text).properties(height=330)


# ---------- the SIREN decoder in NumPy, the same network as src/siren.py ----------

WIDTH, HIDDEN, W0 = 46, 9, 20.0


@st.cache_data
def siren_layers(cube):
    flat = np.fromfile(D3 / "siren" / "weights" / f"{cube}.bin", dtype="<f2").astype(np.float32)
    dims, layers, i = [2] + [WIDTH] * HIDDEN + [N_BANDS], [], 0
    for a, b in zip(dims[:-1], dims[1:]):
        w = flat[i:i + a * b].reshape(b, a); i += a * b
        layers.append((w, flat[i:i + b])); i += b
    assert i == flat.size, "unexpected number of weights"
    return layers


def siren_decode(cube, rows, cols):
    """Spectra from 0 to 1 at the given positions, in pixels of the region. Positions may lie between pixels."""
    x = np.stack([rows, cols], axis=1).astype(np.float32) * (2 / (ROI_SIZE - 1)) - 1
    layers = siren_layers(cube)
    for w, b in layers[:-1]:
        x = np.sin(W0 * (x @ w.T + b))
    w, b = layers[-1]
    return np.clip((x @ w.T + b + 1) / 2, 0, 1)


@st.cache_data
def siren_range(cube):
    """1st and 99th percentile of every band on the fruit, so a picture keeps its brightness when zoomed."""
    r, c = (g.ravel() for g in np.meshgrid(np.linspace(0, ROI_SIZE - 1, 96), np.linspace(0, ROI_SIZE - 1, 96), indexing="ij"))
    middle = (ROI_SIZE - 1) / 2
    on_fruit = np.hypot(r - middle, c - middle) < 0.42 * ROI_SIZE           # leaves out the bright corners around the fruit
    return np.percentile(siren_decode(cube, r[on_fruit], c[on_fruit]), [1, 99], axis=0)


def stretch(image, reference=None):
    """Scale to 0 to 1 between the 1st and 99th percentile, per color."""
    ref = image if reference is None else reference
    lo, hi = np.percentile(ref.reshape(-1, ref.shape[-1]), [1, 99], axis=0)
    return np.clip((image - lo) / np.maximum(hi - lo, 1e-6), 0, 1)
