import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from common import VERSIONS, color_scale, confusion_chart, cross_predictions, read_csv

st.title("Cross test")
st.markdown("**Is a compressed image a direct replacement for the original?** Here the ten classifiers trained on raw images are tested on every version of the same 78 test images. Nothing is retrained.")

runs = read_csv("results/04c_cross_test/cross_runs.csv")
runs["Version"] = runs.tested_on.map(VERSIONS)
names = list(VERSIONS.values())
mean = runs.groupby("tested_on").cube_macro_f1.mean()
own = runs.groupby("tested_on").own_classifier_cube_macro_f1.mean()

left, right = st.columns([1.2, 1], gap="large")
with left:
    base = alt.Chart(runs).encode(x=alt.X("Version:N", sort=names, title="Tested on", axis=alt.Axis(labelAngle=0, labelFontSize=13)), y=alt.Y("cube_macro_f1:Q", title="Macro F1", scale=alt.Scale(domain=[0.4, 0.85])))
    lines = base.mark_line(color="#c2c2c2", strokeWidth=1).encode(detail="seed:N")
    dots = base.mark_circle(size=70, opacity=1).encode(color=alt.Color("Version:N", scale=color_scale(names), legend=None), tooltip=["Version", "seed", alt.Tooltip("cube_macro_f1:Q", title="Macro F1", format=".3f")])
    middle = base.mark_line(color="#191919", strokeWidth=3).encode(y="mean(cube_macro_f1):Q")
    st.altair_chart((lines + dots + middle).properties(height=360), width="stretch")
    st.caption("Each thin line is one classifier trained on raw images. The black line is the mean. The vertical axis does not start at 0.")
with right:
    table = pd.DataFrame({"Trained on raw": mean, "Trained on the same version": own, "Same answer as for raw": runs.groupby("tested_on").same_stage_as_raw.mean()}).loc[list(VERSIONS)].rename(index=VERSIONS).rename_axis(None)
    st.table(table.style.format({"Trained on raw": "{:.3f}", "Trained on the same version": "{:.3f}", "Same answer as for raw": "{:.0%}"}))
    st.caption("The first two columns are mean macro F1. For PCA, the classifiers of the second column were trained on the 29 scores and not on rebuilt images.")
    st.markdown(f"""
**What it shows**
- With SIREN images, the score falls from {mean['raw']:.3f} to {mean['siren']:.3f}. Classifiers trained on SIREN images reach {own['siren']:.3f}.
- This suggests that SIREN keeps the information in a changed form, so training has to use the same compression.
- SIREN and JPEG have nearly the same PSNR, yet SIREN falls further. PSNR alone does not predict this.
""")

st.subheader("Which stages are mixed up")
version = st.segmented_control("Raw classifiers tested on", names, default="SIREN") or "SIREN"
probs, _, labels = cross_predictions()
st.altair_chart(confusion_chart(probs[{v: k for k, v in VERSIONS.items()}[version]], np.asarray(labels)), width="stretch")
st.caption("Percent of the images of each true stage, all ten classifiers together.")
with st.expander("A possible reason"):
    st.markdown("""
SIREN removes most of the fine detail between neighbouring pixels, JPEG removes a little less, and PCA keeps most of it.
The scores fall in the same order. The raw classifiers may rely on fine detail that the compressed images no longer have.
This fits the measurements, but it has not been tested directly.
""")
