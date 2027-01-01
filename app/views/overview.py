import json

import altair as alt
import pandas as pd
import streamlit as st

from common import REPO_URL, RESULTS, ROI_SIZE, N_BANDS, SHOW_PAPAYA_IMAGES, caption, color_scale, fidelity, paper_table, read_csv

fid = fidelity()
siren_runs = read_csv("results/03_datasets/siren/encode_runs.csv")
f1 = read_csv("results/04_classify/classify_runs.csv").groupby("dataset").test_cube_macro_f1.agg(["mean", "std"])
cross_f1 = read_csv("results/04c_cross_test/cross_runs.csv").groupby("tested_on").cube_macro_f1.agg(["mean", "std"])
friedman = json.loads((RESULTS / "04d_statistical_test" / "friedman.json").read_text())
pairs = read_csv("results/04d_statistical_test/wilcoxon_holm.csv").set_index(["a", "b"])
raw_mb = ROI_SIZE ** 2 * N_BANDS * 4 / 1e6
siren_kb = fid.loc["SIREN", "Stored size, MB"] * 1000

st.html(f"""
<div class="paper-head">
<h1>Assessing Implicit Neural Representation-Based Compression as a Pre-Processing Framework for Hyperspectral Deep Learning</h1>
<div class="name">Franz Jerick T. Sazon</div>
<div>BS Data Science, University of the Philippines Mindanao</div>
<div>Adviser: Cinmayii A. Garillos-Manliguez, Ph.D.</div>
<div class="note">Undergraduate thesis in progress</div>
<div><a href="{REPO_URL}">Code and results</a> &nbsp;|&nbsp; <a href="https://doi.org/10.3390/s21041288">Dataset paper</a></div>
</div>""")

st.header("Abstract")
st.markdown(f"""
A hyperspectral image records many narrow bands of light for every pixel, which makes it large to store and difficult to use in deep learning.
This study stores each image as the weights of a small neural network, called a SIREN, and tests whether the decoded images can still be used to classify the maturity of papaya fruits.
The data are 512 images of 109 fruits in six maturity stages, and PCA and JPEG are used for comparison.
SIREN reduced each image region from {raw_mb:.0f} MB to {siren_kb:.0f} KB.
Classifiers trained on SIREN patches had a mean macro F1-score of {f1.loc['siren', 'mean']:.3f}, against {f1.loc['raw', 'mean']:.3f} for the original patches, and the difference was not significant.
However, the score fell to {cross_f1.loc['siren', 'mean']:.3f} when classifiers trained on the original patches were given SIREN patches.
In this study, SIREN patches were therefore usable when the classifier was also trained on them, but not as a direct replacement for the original data.
""")
if SHOW_PAPAYA_IMAGES:
    st.page_link("views/decode.py", label="Decode a papaya image from its stored weights", icon=":material/arrow_forward:")

st.header("1. Method")
st.markdown("""
One SIREN is trained for each image. It takes the position of a pixel and gives its 150 band values, and its weights are stored in place of the image.
Nine patches are then decoded from the weights and given to a classifier. The same classifier is also trained on the original patches, called Raw, and on patches from PCA and JPEG.
""")
st.container(horizontal_alignment="center").graphviz_chart("""
digraph { rankdir=TB; bgcolor="transparent"; ranksep=0.3; nodesep=0.15; node [shape=box, color="#191919", fontname="Times New Roman", fontsize=14, penwidth=1]; edge [color="#191919", arrowsize=0.7, penwidth=0.9];
image [label="Papaya image\\n1024 x 1024 pixels, 150 bands"];
raw [label="Raw\\nno compression"]; siren [label="SIREN\\nnetwork weights", penwidth=2.2]; pca [label="PCA\\n29 components"]; jpeg [label="JPEG\\none file per band"];
patch [label="Nine patches\\n32 x 32 pixels"]; net [label="AlexNet\\nclassifier"]; out [label="Maturity stage\\nMS1 to MS6"];
image -> {raw siren pca jpeg} -> patch -> net -> out; }
""", width="content")
caption("Figure 1", "Steps of the study. Each of the four versions of the data has its own classifiers, trained with the same settings and ten random seeds.")

st.header("2. Results")
caption("Table 1", "Storage, reconstruction quality and classification scores.")
order = ["SIREN", "PCA", "JPEG"]
keys = ["siren", "pca", "jpeg_q17"]


def row(label, raw, column, *forms):
    """One form for all three methods, or one for each."""
    return [label, raw] + [form.format(fid.loc[m, column]) for m, form in zip(order, forms * 3 if len(forms) == 1 else forms)]


def score(table):
    return [f"{table.loc[k, 'mean']:.3f} ± {table.loc[k, 'std']:.3f}" for k in ["raw"] + keys]


paper_table(["", "Raw"] + order, [
    row("Stored size, MB", f"{raw_mb:.1f}", "Stored size, MB", "{:.3f}", "{:.1f}", "{:.2f}"),
    row("Compression ratio", "1", "Compression ratio", "{:,.0f}", "{:.1f}", "{:.0f}"),
    row("PSNR, dB", "n/a", "PSNR, dB", "{:.2f}"),
    row("SSIM", "n/a", "SSIM", "{:.3f}"),
    row("SAM, rad", "n/a", "SAM, rad", "{:.3f}"),
    ["Macro F1, own classifier"] + score(f1),
    ["Macro F1, Raw classifier"] + score(cross_f1)])
st.caption("Size and quality are means over 512 images. Macro F1 is the mean ± standard deviation of ten seeds on 78 test images. "
           "A higher PSNR and SSIM and a lower SAM mean a closer copy. For the Raw classifier, the PCA images are rebuilt to 150 bands.")

points = pd.DataFrame({"Method": ["Raw"] + order, "Compression ratio": [1.0] + [fid.loc[m, "Compression ratio"] for m in order],
                       "Macro F1": f1.loc[["raw"] + keys, "mean"].values, "sd": f1.loc[["raw"] + keys, "std"].values})
points["low"], points["high"] = points["Macro F1"] - points.sd, points["Macro F1"] + points.sd
base = alt.Chart(points).encode(x=alt.X("Compression ratio:Q", title="Compression ratio, logarithmic scale", scale=alt.Scale(type="log", domain=[0.7, 40000]), axis=alt.Axis(values=[1, 10, 100, 1000, 10000], format=",", grid=False)),
                                color=alt.Color("Method:N", scale=color_scale(["Raw"] + order), legend=None))
scale = alt.Scale(domain=[0.65, 0.82])
bars = base.mark_rule(strokeWidth=2).encode(y=alt.Y("low:Q", title="Macro F1, own classifier", scale=scale), y2="high:Q")
dots = base.mark_circle(size=170, opacity=1).encode(y=alt.Y("Macro F1:Q", scale=scale), tooltip=["Method", alt.Tooltip("Compression ratio:Q", format=",.1f"), alt.Tooltip("Macro F1:Q", format=".3f")])
names = base.mark_text(dx=12, align="left", fontSize=14).encode(y=alt.Y("Macro F1:Q", scale=scale), text="Method:N")
st.altair_chart((bars + dots + names).properties(height=320), width="stretch")
caption("Figure 2", "Macro F1-score against compression ratio, for classifiers trained and tested on the same version of the data. The bars show one standard deviation. The vertical axis does not start at 0.")

st.markdown(f"""
- **Storage.** SIREN had the smallest stored size. JPEG had nearly the same PSNR but took about {fid.loc['JPEG', 'Stored size, MB'] * 1000 / siren_kb:.0f} times the storage.
- **Classification.** The Friedman test found a difference among the four versions, with p = {friedman["p_value"]:.3f}. In the pairwise tests with Holm correction, only PCA and JPEG differed, with p = {pairs.loc[("pca", "jpeg_q17"), "p_holm"]:.3f}. No significant difference was found between SIREN and the others, which does not prove that they are equal.
- **Cross test.** When the classifiers trained on Raw were tested on SIREN images, the score fell from {f1.loc['raw', 'mean']:.3f} to {cross_f1.loc['siren', 'mean']:.3f}, the largest drop of the three methods.
""")

st.header("3. Limitations")
st.markdown(f"""
- The study used one dataset, one classifier and one split with 17 test fruits. The spread over seeds does not show how the scores would change with other fruits.
- SIREN was the slowest method to encode, at about {siren_runs.train_s.mean():.0f} seconds per image on an RTX 3080.
- Decoded SIREN patches keep all 150 bands, so the method saves storage but does not make the classifier smaller.
- The methods were not matched on stored size, so the scores do not rank them at equal storage.
""")

st.header("4. Technical details")
with st.expander("Data, methods and training settings"):
    st.markdown("""
- **Data.** 512 images of 109 papayas in six maturity stages, selected from the dataset of Garillos-Manliguez and Chiang, 2021. Split 70/15/15 by fruit, so no papaya is in two sets.
- **SIREN.** Position to 150 bands, 24,484 weights stored as 16-bit numbers, 30,000 training steps per image.
- **PCA.** 29 components that keep 99 percent of the variance, fitted on the training images only.
- **JPEG.** Every band as its own image at quality 17, chosen so that the mean PSNR is close to that of SIREN.
- **Classifier.** The AlexNet of the dataset paper, trained on single patches. An image is classified from the mean output of its nine patches. Ten seeds per version on an RTX 4060.
""")

st.header("References")
st.markdown("""
- Garillos-Manliguez, C. A., and Chiang, J. Y. (2021). Multimodal deep learning and visible-light and hyperspectral imaging for fruit maturity estimation. *Sensors*, 21(4), 1288. [doi.org/10.3390/s21041288](https://doi.org/10.3390/s21041288)
- Rezasoltani, S., and Qureshi, F. Z. (2023). Hyperspectral image compression using implicit neural representation. [arxiv.org/abs/2302.04129](https://arxiv.org/abs/2302.04129)
- Sitzmann, V., Martel, J. N. P., Bergman, A. W., Lindell, D. B., and Wetzstein, G. (2020). Implicit neural representations with periodic activation functions. [arxiv.org/abs/2006.09661](https://arxiv.org/abs/2006.09661)
""")
