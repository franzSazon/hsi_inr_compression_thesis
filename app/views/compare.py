import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from common import RGB_BANDS, SAMPLES, STAGES, VERSIONS, WAVELENGTHS, color_scale, stretch

st.title("Compare the methods")
st.markdown("The same patches of one papaya, uncompressed and after each method. These patches are what the classifier works with.")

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
options = ["False colour"] + [f"{WAVELENGTHS[k]:.0f} nm" for k in bands]
view = c.selectbox("Show", options)
chosen = [bands.index(k) for k in RGB_BANDS] if view == "False colour" else [options.index(view) - 1]


def picture(values):
    """Nine patches in their three by three order, or one, enlarged without smoothing."""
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
    n = 640 // len(x)
    return x.repeat(n, axis=0).repeat(n, axis=1)


for column, (key, name) in zip(st.columns(4), VERSIONS.items()):
    column.markdown(f"**{name}**")
    column.image(picture(z[key]), width="stretch")
    column.caption("The original" if key == "raw" else f"PSNR against Raw {float(z[f'{key}_psnr']):.1f} dB")
st.markdown("SIREN looks smooth, JPEG shows blocks of 8 x 8 pixels, and PCA keeps most of the grain of the original.")

st.subheader("Mean spectrum of the patch")
index = 4 if patch == "All nine" else int(patch.split()[1]) - 1
st.caption("Patch 5, the middle one" if patch == "All nine" else patch)
spectra = pd.concat([pd.DataFrame({"Wavelength, nm": WAVELENGTHS, "Reflectance": z[f"{k}_mean"][index], "Version": n}) for k, n in VERSIONS.items()])
st.altair_chart(alt.Chart(spectra).mark_line().encode(
    x=alt.X("Wavelength, nm:Q", scale=alt.Scale(domain=[470, 900])), y="Reflectance:Q", color=alt.Color("Version:N", scale=color_scale(VERSIONS.values()), legend=alt.Legend(orient="top", title=None)),
    strokeDash=alt.StrokeDash("Version:N", scale=alt.Scale(domain=list(VERSIONS.values()), range=[[1, 0], [6, 3], [2, 2], [8, 2, 2, 2]]), legend=None),
    tooltip=["Version", alt.Tooltip("Wavelength, nm:Q", format=".0f"), alt.Tooltip("Reflectance:Q", format=".3f")]).properties(height=300), width="stretch")

if (SAMPLES / "detail_kept.csv").is_file():
    st.subheader("How much detail is kept")
    detail = pd.read_csv(SAMPLES / "detail_kept.csv")
    detail["Version"] = detail.version.map(VERSIONS)
    names = list(VERSIONS.values())[1:]
    for column, field, title in zip(st.columns(2, gap="large"), ("kept", "agreement"), ("Amount of variation, share of Raw", "Agreement with Raw")):
        base = alt.Chart(detail).encode(x=alt.X("cycles_per_pixel:Q", title="Broad patterns   <   cycles per pixel   >   pixel to pixel"))
        band = base.mark_area(opacity=0.18).encode(y=alt.Y(f"{field}_p5:Q", title=None), y2=f"{field}_p95:Q", color=alt.Color("Version:N", scale=color_scale(names), legend=alt.Legend(orient="top", title=None, symbolOpacity=1, symbolType="stroke", symbolStrokeWidth=3)))
        line = base.mark_line(point=True, strokeWidth=2.5).encode(y=alt.Y(f"{field}_median:Q", title=None), color=alt.Color("Version:N", scale=color_scale(names)),
                                                              tooltip=["Version", alt.Tooltip("cycles_per_pixel:Q", format=".3f"), alt.Tooltip(f"{field}_median:Q", format=".2f")])
        column.markdown(f"**{title}**")
        column.altair_chart((band + line).properties(height=300), width="stretch")
    st.caption("Median over the 78 test images, with the 5th to 95th percentile as a band. A value of 1 is the same as Raw.")
with st.expander("About these pictures"):
    st.markdown("""
- All versions of a papaya share one colour stretch, set from its raw patches.
- False colour uses the bands nearest 640, 550 and 470 nm. These are not the colours the eye would see.
- The patches lie 256 pixels apart on the fruit, so neighbours in the picture do not touch on the papaya.
- PCA rebuilt is the 150 bands made again from the 29 scores. The PCA classifier was trained on the scores.
- The samples are stored with 8 bits and fewer bands to keep the app small. PSNR and the mean spectra come from the full data.
""")
