import altair as alt
import pandas as pd
import streamlit as st

from common import COLORS, REPO_URL, ROI_SIZE, N_BANDS, SHOW_PAPAYA_IMAGES, color_scale, fidelity, read_csv

st.title("Compressing hyperspectral papaya images with a neural network")
st.markdown("**Can a classifier still tell how ripe a papaya is after its image is stored at about 1/12,800 of its size?**")
st.markdown(f"Franz Jerick T. Sazon, University of the Philippines Mindanao. [Code and results on GitHub]({REPO_URL})")

fid = fidelity()
runs = read_csv("results/04_classify/classify_runs.csv")
cross = read_csv("results/04c_cross_test/cross_runs.csv")
f1 = runs.groupby("dataset").test_cube_macro_f1.agg(["mean", "std"])
cross_f1 = cross.groupby("tested_on").cube_macro_f1.mean()
raw_mb = ROI_SIZE ** 2 * N_BANDS * 4 / 1e6

a, b, c, d = st.columns(4)
a.metric("Stored size of one image", f"{fid.loc['SIREN', 'Stored size, MB'] * 1000:.0f} KB", help=f"The uncompressed image region is {raw_mb:.0f} MB as 32-bit numbers.")
b.metric("Compression ratio", f"{fid.loc['SIREN', 'Compression ratio']:,.0f}")
c.metric("Macro F1, trained on compressed", f"{f1.loc['siren', 'mean']:.3f}", help=f"Raw images: {f1.loc['raw', 'mean']:.3f}. Mean of ten training runs on 78 test images.")
d.metric("Macro F1, raw to compressed", f"{cross_f1['siren']:.3f}", help="Trained on raw images and tested on compressed ones.")

st.markdown(f"""
A hyperspectral camera records 150 narrow colour bands instead of three, so one image takes hundreds of megabytes.
This project trains one small neural network, called a SIREN, for each image. The network learns to give the 150 band values
at any position, and its weights are stored in place of the image. JPEG and PCA are the comparison methods.

**What the results show**
- Classifiers trained on SIREN images reached a mean macro F1 of {f1.loc['siren', 'mean']:.3f}, against {f1.loc['raw', 'mean']:.3f} for raw images.
- Classifiers trained on raw images dropped to {cross_f1['siren']:.3f} when tested on SIREN images. The compression has to be used in training as well.
- PCA had the highest mean score, {f1.loc['pca', 'mean']:.3f}, at a much lower compression ratio of {fid.loc['PCA', 'Compression ratio']:.1f}.
""")

st.subheader("How it works")
st.graphviz_chart("""
digraph { rankdir=LR; bgcolor="transparent"; node [shape=box, style="rounded,filled", fillcolor="#f3f7fd", color="#257de0", fontname="Helvetica", fontsize=12]; edge [color="#666666"];
raw [label="Papaya image\\n1024 x 1024 pixels, 150 bands"];
siren [label="SIREN\\nweights stored"]; jpeg [label="JPEG\\none file per band"]; pca [label="PCA\\n29 scores per pixel"];
patch [label="Nine patches\\n32 x 32 pixels"]; net [label="MD-AlexNet\\nclassifier"]; out [label="Ripeness stage\\nMS1 to MS6"];
raw -> siren -> patch; raw -> jpeg -> patch; raw -> pca -> patch; raw -> patch [label="no compression", fontname="Helvetica", fontsize=10]; patch -> net -> out; }
""", width="stretch")

st.subheader("Size, quality and classification")
table = fid.copy()
table["Macro F1"] = [f1.loc[k, "mean"] for k in ("siren", "jpeg_q17", "pca")]
raw = pd.DataFrame({"Stored size, MB": raw_mb, "Compression ratio": 1.0, "Macro F1": f1.loc["raw", "mean"]}, index=["Raw"])
table = pd.concat([raw, table])
table = table[["Stored size, MB", "Compression ratio", "PSNR, dB", "SSIM", "SAM, rad", "Macro F1"]]
st.table(table.style.format({"Stored size, MB": "{:,.3f}", "Compression ratio": "{:,.0f}", "PSNR, dB": "{:.2f}", "SSIM": "{:.3f}", "SAM, rad": "{:.4f}", "Macro F1": "{:.3f}"}, na_rep="n/a"))
st.caption("Size and quality are means over 512 images. PSNR and SSIM are higher for a closer copy, and SAM is lower. Macro F1 is the mean of ten training runs on 78 test images.")
points = table.reset_index(names="Method")
chart = alt.Chart(points).encode(x=alt.X("Compression ratio:Q", scale=alt.Scale(type="log", domain=[0.7, 40000]), axis=alt.Axis(values=[1, 10, 100, 1000, 10000], format=",", grid=False)),
                                 y=alt.Y("Macro F1:Q", scale=alt.Scale(domain=[0.6, 0.85]), title="Test macro F1"))
dots = chart.mark_circle(size=170, opacity=1).encode(color=alt.Color("Method:N", scale=color_scale(["Raw", "SIREN", "JPEG q17", "PCA"]), legend=None),
                                                     tooltip=["Method", alt.Tooltip("Compression ratio:Q", format=",.0f"), alt.Tooltip("Macro F1:Q", format=".3f")])
st.altair_chart(dots + chart.mark_text(dy=-16, fontSize=13, color="#191919").encode(text="Method:N"), width="stretch")
st.caption("The vertical axis does not start at 0. The compression axis is logarithmic.")

st.subheader("Limits")
st.markdown("""
- The test set has 78 images of 17 papayas. The spread between training runs does not show how much the scores would change with other fruit.
- The scores are compared descriptively. No statistical test has been done yet, so no method is called better than another here.
- Decoded images are as large as the originals, so the method saves storage but does not make the classifier faster.
- Encoding is slow, about 81 seconds per image on an RTX 3080.
""")
with st.expander("Technical details"):
    st.markdown("""
- **Data.** 512 images of 109 papayas in six maturity stages, a subset selected from the papaya dataset of [Garillos-Manliguez and Chiang, 2021](https://doi.org/10.3390/s21041288). Split 70/15/15 by fruit, so no papaya is in two sets.
- **SIREN.** Position to 150 bands, 24,484 weights stored as 16-bit numbers, 30,000 training steps per image. Based on [Rezasoltani and Qureshi, 2023](https://arxiv.org/abs/2302.04129).
- **JPEG.** Every band as its own image at quality 17, chosen by a fixed rule to match the mean PSNR of the SIREN.
- **PCA.** 29 components that keep 99 percent of the variance, fitted on the training images only.
- **Classifier.** MD-AlexNet from the dataset paper, trained on single patches. An image is classified from the mean output of its nine patches. Ten seeds per method on an RTX 4060.
""")
if SHOW_PAPAYA_IMAGES:
    st.page_link("views/decode.py", label="Next: decode a papaya from its 49 KB file", icon=":material/arrow_forward:")
