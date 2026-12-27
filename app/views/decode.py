import time

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from common import RGB_BANDS, ROI_SIZE, STAGES, WAVELENGTHS, master, read_csv, siren_decode, siren_range

st.title("Decode a papaya")
st.markdown("This picture is calculated from a small file of network weights each time you change a setting. The image itself is not stored.")

info, runs = master(), read_csv("results/03_datasets/siren/encode_runs.csv").set_index("cube")
controls, picture = st.columns([1, 2], gap="large")
with controls:
    stage = st.selectbox("Maturity stage", STAGES, index=4, format_func=lambda s: f"{s}, {info[info.Stage == s].Stage_name.iloc[0]}")
    cube = st.selectbox("Papaya image", sorted(info[info.Stage == stage].index), help="Fruit number, day of recording and side of the fruit")
    view = st.segmented_control("Show", ["False colour", "One wavelength"], default="False colour") or "False colour"
    nm = st.slider("Wavelength, nm", 470, 900, 700, step=5, disabled=view == "False colour")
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
bands = RGB_BANDS if view == "False colour" else [int(np.abs(WAVELENGTHS - nm).argmin())]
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
    st.caption(f"{SIDE} x {SIDE} positions with 150 bands each, decoded in {seconds:.2f} s on the processor of this server. The red cross marks the chosen position.")

with controls:
    a, b = st.columns(2)
    a.metric("File size", f"{runs.loc[cube, 'weight_bytes'] / 1000:.0f} KB")
    b.metric("PSNR", f"{runs.loc[cube, 'psnr_db']:.1f} dB")

point = siren_decode(cube, np.array([row]), np.array([col]))[0]
st.subheader("Spectrum at the red cross")
st.altair_chart(alt.Chart(pd.DataFrame({"Wavelength, nm": WAVELENGTHS, "Reflectance": point})).mark_line(color="#f47230", strokeWidth=2.5)
                .encode(x=alt.X("Wavelength, nm:Q", scale=alt.Scale(domain=[470, 900])), y=alt.Y("Reflectance:Q", scale=alt.Scale(domain=[0, 1])),
                        tooltip=[alt.Tooltip("Wavelength, nm:Q", format=".0f"), alt.Tooltip("Reflectance:Q", format=".3f")]).properties(height=260), width="stretch")
with st.expander("What am I looking at?"):
    st.markdown("""
- **False colour** shows the bands nearest 640, 550 and 470 nm as red, green and blue. The camera starts at 470 nm, so these are not the colours the eye would see.
- **Zooming in** does not show pixels, because the network can be asked for any position between them. It does not add detail that was never stored.
- **It looks smooth** because 24,484 weights cannot hold the fine texture and noise of the original.
- Edges and corners can look odd. Pixels without valid data were left out when the network was trained.
""")
