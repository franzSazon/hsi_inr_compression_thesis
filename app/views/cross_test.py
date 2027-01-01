import altair as alt
import numpy as np
import streamlit as st

from common import VERSIONS, caption, color_scale, confusion_chart, cross_predictions, page_head, paper_table, read_csv

page_head("Cross test", "The ten classifiers trained on Raw are tested on every version of the same 78 test images, with no further training. This checks whether a compressed image can directly replace the original.")

runs = read_csv("results/04c_cross_test/cross_runs.csv")
runs["Version"] = runs.tested_on.map(VERSIONS)
names = list(VERSIONS.values())
groups = runs.groupby("tested_on")
mean, own = groups.cube_macro_f1.mean(), groups.own_classifier_cube_macro_f1.mean()

st.header("1. Scores of the Raw classifiers")
base = alt.Chart(runs).encode(x=alt.X("Version:N", sort=names, title="Tested on", axis=alt.Axis(labelAngle=0, labelFlush=False, labelFontSize=14)),
                              y=alt.Y("cube_macro_f1:Q", title="Macro F1", scale=alt.Scale(domain=[0.4, 0.85]), axis=alt.Axis(tickCount=6)))
lines = base.mark_line(color="#c2c2c2", strokeWidth=1).encode(detail="seed:N")
dots = base.mark_circle(size=80, opacity=1).encode(color=alt.Color("Version:N", scale=color_scale(names), legend=None), tooltip=["Version", "seed", alt.Tooltip("cube_macro_f1:Q", title="Macro F1", format=".3f")])
middle = base.mark_tick(color="#191919", thickness=3, size=60).encode(y="mean(cube_macro_f1):Q", tooltip=["Version", alt.Tooltip("mean(cube_macro_f1):Q", title="Mean", format=".3f")])
st.altair_chart((lines + dots + middle).properties(height=360), width="stretch")
caption("Figure 1", "Macro F1-score of the ten classifiers trained on Raw, tested on each version. Each thin line follows one classifier, and the black marks are the means. The vertical axis does not start at 0.")


def score(version, column):
    g = groups.get_group(version)[column]
    return f"{g.mean():.3f} ± {g.std():.3f}"


caption("Table 1", "Macro F1-scores of the Raw classifiers and of the classifiers trained on each version.")
paper_table(["Tested on", "Raw classifier", "Own classifier", "Same stage as for Raw"],
            [[n, score(v, "cube_macro_f1"), score(v, "own_classifier_cube_macro_f1"), f"{groups.get_group(v).same_stage_as_raw.mean():.0%}"] for v, n in VERSIONS.items()])
st.caption("Mean ± standard deviation of ten seeds. The last column is the share of images that the Raw classifier gives the same stage as it gives the Raw image. "
           "PCA rebuilt is the 150 bands made again from the 29 scores, while the own classifiers of PCA were trained on the scores.")
st.markdown(f"""
- **SIREN.** The score of the Raw classifiers fell from {mean['raw']:.3f} to {mean['siren']:.3f}, while classifiers trained on SIREN reached {own['siren']:.3f}. SIREN images can therefore train a new classifier, but they did not work as a direct replacement for the originals.
- **Comparison with JPEG.** SIREN and JPEG have nearly the same mean PSNR, but the score fell further with SIREN. In this study, PSNR alone did not show how well a compressed image could replace the original.
- **PCA rebuilt.** This version had the smallest drop, from {mean['raw']:.3f} to {mean['pca']:.3f}.
""")

st.header("2. Confusion between stages")
version = st.segmented_control("Version shown in Figure 2", names, default="SIREN") or "SIREN"
probs, _, labels = cross_predictions()
st.altair_chart(confusion_chart(probs[{v: k for k, v in VERSIONS.items()}[version]], np.asarray(labels)), width="stretch")
caption("Figure 2", f"Confusion matrix of the Raw classifiers tested on {version}, in percent of the images of each true stage, with the ten classifiers together.")

st.header("3. Possible explanation")
st.markdown("""
SIREN keeps the least of the fine detail between neighboring pixels, JPEG keeps slightly more, and PCA keeps most of it, as shown on the Compare methods page.
The drops in score follow the same order. One possible reason is that the Raw classifiers rely partly on fine detail that the compressed images no longer have.
This agrees with the measurements, but it was not tested directly.
""")
