import time

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from common import COLORS, RGB_BANDS, ROI_SIZE, STAGES, WAVELENGTHS, caption, master, page_head, paper_table, read_csv, siren_decode, siren_range

page_head("Decode a papaya", "The image below is calculated from the stored weights of one SIREN each time a setting is changed. The app does not hold the original image.")

info, runs = master(), read_csv("results/03_datasets/siren/encode_runs.csv").set_index("cube")
picture, controls = st.columns([1.7, 1], gap="large")          # the image comes first on a phone
with controls:
    stage = st.selectbox("Maturity stage", STAGES, index=4, format_func=lambda s: f"{s}, {info[info.Stage == s].Stage_name.iloc[0]}")
    cube = st.selectbox("Papaya image", sorted(info[info.Stage == stage].index), help="The name gives the fruit, the measurement day and the scanned side.")
    view = st.segmented_control("Show", ["False color", "One wavelength"], default="False color") or "False color"
    nm = st.slider("Wavelength, nm", 470, 900, 700, step=5, disabled=view == "False color")
    zoom = st.select_slider("Zoom", [1, 2, 4, 8, 16], value=1, format_func=lambda z: f"{z}x")
    row = st.slider("Position, top to bottom", 0, ROI_SIZE - 1, ROI_SIZE // 2)
    col = st.slider("Position, left to right", 0, ROI_SIZE - 1, ROI_SIZE // 2)

SIDE = 360
span = ROI_SIZE / zoom
top = float(np.clip(row - span / 2, 0, ROI_SIZE - span))
left = float(np.clip(col - span / 2, 0, ROI_SIZE - span))
r, c = np.meshgrid(np.linspace(top, top + span - 1, SIDE), np.linspace(left, left + span - 1, SIDE), indexing="ij")
t0 = time.perf_counter()
spectra = siren_decode(cube, r.ravel(), c.ravel()).reshape(SIDE, SIDE, -1)
seconds = time.perf_counter() - t0
bands = RGB_BANDS if view == "False color" else [int(np.abs(WAVELENGTHS - nm).argmin())]
lo, hi = siren_range(cube)[:, bands]
image = np.clip((spectra[..., bands] - lo) / np.maximum(hi - lo, 1e-6), 0, 1)
image = np.repeat(image, 3, axis=2) if len(bands) == 1 else image.copy()
i, j = round((row - top) / span * SIDE), round((col - left) / span * SIDE)              # mark the chosen position
i, j = min(max(i, 0), SIDE - 1), min(max(j, 0), SIDE - 1)
for d in range(4, 11):
    for y, x in ((i - d, j), (i + d, j), (i, j - d), (i, j + d)):
        if 0 <= y < SIDE and 0 <= x < SIDE:
            image[y, x] = (1, 0, 0.35)
with picture:
    st.image(image, width="stretch")
    shown = "in false color" if view == "False color" else f"at {WAVELENGTHS[bands[0]]:.0f} nm"
    caption("Figure 1", f"Image {cube} decoded from its SIREN weights, shown {shown} at {zoom}x zoom. The red cross marks the chosen position. "
                        f"The {SIDE} x {SIDE} positions with 150 bands each were decoded in {seconds:.2f} s on a processor, without a GPU.")

caption("Table 1", "The chosen image.")
chosen = info.loc[cube]
paper_table(["Fruit", "Day", "Side", "Stage", "Set", "Stored size", "PSNR"],
            [[chosen.Sample_ID, chosen.Day, chosen.Side, chosen.Stage, {"train": "Training", "val": "Validation", "test": "Test"}[chosen.Split],
              f"{runs.loc[cube, 'weight_bytes'] / 1000:.0f} KB", f"{runs.loc[cube, 'psnr_db']:.1f} dB"]])

st.header("Spectrum at the chosen position")
point = siren_decode(cube, np.array([row]), np.array([col]))[0]
st.altair_chart(alt.Chart(pd.DataFrame({"Wavelength, nm": WAVELENGTHS, "Reflectance": point})).mark_line(color=COLORS["SIREN"], strokeWidth=2.5)
                .encode(x=alt.X("Wavelength, nm:Q", scale=alt.Scale(domain=[470, 900]), axis=alt.Axis(grid=False)), y=alt.Y("Reflectance:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(tickCount=5)),
                        tooltip=[alt.Tooltip("Wavelength, nm:Q", format=".0f"), alt.Tooltip("Reflectance:Q", format=".3f")]).properties(height=260), width="stretch")
caption("Figure 2", f"The 150 band values that the SIREN gives at row {row} and column {col}, marked by the red cross in Figure 1.")

with st.expander("Notes on the image"):
    st.markdown("""
- **False color.** The bands nearest 640, 550 and 470 nm are shown as red, green and blue. The camera starts at 470 nm, so these are not the colors that the eye would see.
- **Zoom.** The network can be asked for any position, including positions between pixels. Zooming in therefore shows a smooth image, but it does not add detail that was not stored.
- **Smoothness.** The stored network keeps the larger structures of the fruit and smooths the fine texture and noise of the original.
- **Edges and corners.** Pixels without valid data were left out when the network was trained, so the values there have no meaning.
- **PSNR.** This is measured over the whole image region against the original. A higher value means a closer copy.
""")
