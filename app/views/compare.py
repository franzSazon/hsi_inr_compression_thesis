import base64
import io

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from common import RGB_BANDS, SAMPLES, STAGES, VERSIONS, WAVELENGTHS, caption, color_scale, page_head, stretch

page_head("Compare methods", "The same patches of one papaya are shown before compression and after each method, with the spectra and the spatial detail that each method keeps.")

files = {f.stem: f for f in sorted(SAMPLES.glob("pap*.npz"))}
if not files:
    st.info("The sample patches have not been exported yet. Run `python scripts/export_app_samples.py` on a computer that has the patch datasets, then reload this page.")
    st.stop()


@st.cache_data
def load(path):
    z = np.load(path)
    return {k: z[k] for k in z.files}


samples = {c: load(str(f)) for c, f in files.items()}
order = sorted(samples, key=lambda c: STAGES.index(str(samples[c]["stage"])))
a, b, c = st.columns(3)
cube = a.selectbox("Papaya image", order, format_func=lambda k: f"{samples[k]['stage']}, {k}")
patch = b.selectbox("Patch", ["All nine"] + [f"Patch {i}" for i in range(1, 10)])
z = samples[cube]
bands = z["bands"].tolist()
options = ["False color"] + [f"{WAVELENGTHS[k]:.0f} nm" for k in bands]
view = c.selectbox("Show", options)
chosen = [bands.index(k) for k in RGB_BANDS] if view == "False color" else [options.index(view) - 1]


def picture(values):
    """Nine patches in their three by three order, or one, as a PNG in text form. The page enlarges it without smoothing."""
    reference = z["raw"][..., chosen].astype(np.float32)
    x = stretch(values[..., chosen].astype(np.float32), reference)
    if patch == "All nine":
        canvas = np.ones((100, 100, x.shape[-1]), np.float32)
        for i, tile in enumerate(x):
            r, k = divmod(i, 3)
            canvas[r * 34:r * 34 + 32, k * 34:k * 34 + 32] = tile
        x = canvas
    else:
        x = x[int(patch.split()[1]) - 1]
    x = np.repeat(x, 3, axis=2) if x.shape[-1] == 1 else x
    file = io.BytesIO()
    Image.fromarray((255 * x).round().astype(np.uint8)).save(file, "PNG")
    return "data:image/png;base64," + base64.b64encode(file.getvalue()).decode()


def note(key):
    return "Original" if key == "raw" else f"PSNR {float(z[f'{key}_psnr']):.1f} dB"


st.html('<div class="patches">' + "".join(
    f'<div><b>{name}</b><img src="{picture(z[key])}" alt="Patches, {name}">{note(key)}</div>'
    for key, name in VERSIONS.items()) + "</div>")
what = "The nine patches" if patch == "All nine" else patch
caption("Figure 1", f"{what} of image {cube}, stage {z['stage']}, {'in false color' if view == 'False color' else 'at ' + view}. PSNR is measured against Raw over the nine patches. "
                    "SIREN smooths the patches, JPEG shows blocks of 8 x 8 pixels, and PCA keeps most of the grain of the original.")

st.header("1. Mean spectrum")
index = 4 if patch == "All nine" else int(patch.split()[1]) - 1
spectra = pd.concat([pd.DataFrame({"Wavelength, nm": WAVELENGTHS, "Reflectance": z[f"{k}_mean"][index], "Difference": z[f"{k}_mean"][index] - z["raw_mean"][index], "Version": n}) for k, n in VERSIONS.items()])
compressed = list(VERSIONS.values())[1:]
x = alt.X("Wavelength, nm:Q", scale=alt.Scale(domain=[470, 900]), axis=alt.Axis(grid=False, tickCount=5))
left, right = st.columns(2, gap="large")
left.markdown("**Raw**")
left.altair_chart(alt.Chart(spectra[spectra.Version == "Raw"]).mark_line(strokeWidth=2.5).encode(
    x=x, y=alt.Y("Reflectance:Q", axis=alt.Axis(tickCount=5)), color=alt.Color("Version:N", scale=color_scale(["Raw"]), legend=None),
    tooltip=[alt.Tooltip("Wavelength, nm:Q", format=".0f"), alt.Tooltip("Reflectance:Q", format=".3f")]).properties(height=300), width="stretch")
right.markdown("**Difference from Raw**")
right.altair_chart(alt.Chart(spectra[spectra.Version != "Raw"]).mark_line(strokeWidth=2).encode(
    x=x, y=alt.Y("Difference:Q", title="Difference in reflectance", axis=alt.Axis(tickCount=5)),
    color=alt.Color("Version:N", scale=color_scale(compressed), legend=alt.Legend(orient="top", title=None)),
    tooltip=["Version", alt.Tooltip("Wavelength, nm:Q", format=".0f"), alt.Tooltip("Difference:Q", format=".4f")]).properties(height=300), width="stretch")
largest = spectra.Difference.abs().max()
caption("Figure 2", f"Mean spectrum of patch {index + 1}{', the middle one' if index == 4 else ''}. The right side shows the difference on its own scale, because the four spectra overlap when they are drawn together. "
                    f"The largest difference for this patch is {largest:.3f}.")

if (SAMPLES / "detail_kept.csv").is_file():
    st.header("2. Spatial detail")
    detail = pd.read_csv(SAMPLES / "detail_kept.csv")
    detail["Version"] = detail.version.map(VERSIONS)
    names = list(VERSIONS.values())[1:]
    for column, field, title in zip(st.columns(2, gap="large"), ("kept", "agreement"), ("Variation kept, as a share of Raw", "Agreement with Raw")):
        base = alt.Chart(detail).encode(x=alt.X("cycles_per_pixel:Q", title="Spatial frequency, cycles per pixel", axis=alt.Axis(grid=False, tickCount=5)))
        band = base.mark_area(opacity=0.18).encode(y=alt.Y(f"{field}_p5:Q", title=None, axis=alt.Axis(tickCount=5)), y2=f"{field}_p95:Q", color=alt.Color("Version:N", scale=color_scale(names), legend=alt.Legend(orient="top", title=None, symbolOpacity=1, symbolType="stroke", symbolStrokeWidth=3)))
        line = base.mark_line(point=True, strokeWidth=2.5).encode(y=alt.Y(f"{field}_median:Q", title=None), color=alt.Color("Version:N", scale=color_scale(names)),
                                                              tooltip=["Version", alt.Tooltip("cycles_per_pixel:Q", format=".3f"), alt.Tooltip(f"{field}_median:Q", format=".2f")])
        column.markdown(f"**{title}**")
        column.altair_chart((band + line).properties(height=300), width="stretch")
    caption("Figure 3", "Spatial detail over the 78 test images. Low frequencies are broad patterns, and 0.5 is change from one pixel to the next. The lines are medians, and the bands run from the 5th to the 95th percentile. "
                        "A value of 1 means the same amount of variation as Raw on the left, and the same pattern as Raw on the right.")
with st.expander("Notes on the patches"):
    st.markdown("""
- **Color.** All versions of a papaya share one color stretch, set from its Raw patches. False color uses the bands nearest 640, 550 and 470 nm, so these are not the colors that the eye would see.
- **Position.** The patches lie 256 pixels apart on the fruit, so patches that are side by side in the picture do not touch on the papaya.
- **PCA rebuilt.** These are the 150 bands made again from the 29 PCA scores. The PCA classifiers were trained on the scores and not on these patches.
- **Stored samples.** The patches in the app are stored with 8 bits and fewer bands to keep the app small. PSNR and the mean spectra come from the full data.
""")
