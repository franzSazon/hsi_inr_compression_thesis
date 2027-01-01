import json

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from common import ARMS, RESULTS, SHADES, STAGES, caption, color_scale, confusion_chart, own_predictions, page_head, paper_table, read_csv

page_head("Classification", "Each version of the data has its own classifiers, which are trained and tested on that version. There are ten training runs per version and 78 test images.")

runs = read_csv("results/04_classify/classify_runs.csv")
runs["Method"] = runs.dataset.map(ARMS)
names = list(ARMS.values())
MEASURES = {"Macro F1": "macro_f1", "Accuracy": "accuracy", "Precision": "precision", "Recall": "recall", "Top-2 accuracy": "top2_accuracy", "ROC AUC": "roc_auc"}

st.header("1. Test scores")
caption("Table 1", "Test scores per image.")
groups = runs.groupby("Method")
paper_table([""] + names, [[label] + [f"{groups.get_group(n)[f'test_cube_{m}'].mean():.3f} ± {groups.get_group(n)[f'test_cube_{m}'].std():.3f}" for n in names] for label, m in MEASURES.items()])
st.caption("Mean ± standard deviation of ten runs.")

label = st.selectbox("Measure shown in Figure 1", list(MEASURES))
column = f"test_cube_{MEASURES[label]}"
base = alt.Chart(runs).encode(x=alt.X("Method:N", sort=names, title=None, axis=alt.Axis(labelAngle=0, labelFlush=False, labelFontSize=14)))
dots = base.mark_circle(size=80, opacity=0.75).encode(y=alt.Y(f"{column}:Q", title=label, scale=alt.Scale(zero=False), axis=alt.Axis(tickCount=6)), xOffset="seed:N", color=alt.Color("Method:N", scale=color_scale(names), legend=None),
                                                     tooltip=["Method", "seed", alt.Tooltip(f"{column}:Q", title=label, format=".3f")])
mean = base.mark_tick(color="#191919", thickness=3, size=70).encode(y=f"mean({column}):Q", tooltip=["Method", alt.Tooltip(f"mean({column}):Q", title="Mean", format=".3f")])
st.altair_chart((dots + mean).properties(height=330), width="stretch")
caption("Figure 1", f"{label} of every training run. Each point is one run, and the black line is the mean. The vertical axis does not start at 0.")

friedman = json.loads((RESULTS / "04d_statistical_test" / "friedman.json").read_text())
pairs = read_csv("results/04d_statistical_test/wilcoxon_holm.csv")
st.markdown(f"""
The macro F1-scores of the four versions were compared with a Friedman test, using the ten seeds as blocks. The test found a difference among them,
with a chi-square of {friedman['statistic']:.2f} and p = {friedman['p_value']:.3f}. Table 2 gives the pairwise tests that followed.
Only PCA and JPEG differed significantly at the 0.05 level. A pair without a significant difference is not proven to be equal.
""")
caption("Table 2", "Pairwise comparison of the macro F1-scores.")
paper_table(["Pair", "Mean difference", "p, Holm corrected", "Significant"],
            [[f"{ARMS[q.a]} and {ARMS[q.b]}", f"{q.mean_difference:+.3f}".replace("-", "\u2212"), f"{q.p_holm:.3f}", "Yes" if q.significant else "No"] for q in pairs.itertuples()])
st.caption("Two-sided exact Wilcoxon signed-rank tests. The difference is the first version minus the second. "
           "All runs share one split of the fruits, so the tests do not cover how the scores would change with other fruits.")

st.header("2. Every test image")
probs, cubes, labels = own_predictions()
rows = []
for arm, p in probs.items():
    right_share = (p.argmax(2) == labels).mean(0)
    rows += [{"Method": ARMS[arm], "Image": c, "Stage": STAGES[y], "Correct runs": int(round(10 * s))} for c, y, s in zip(cubes, labels, right_share)]
grid = pd.DataFrame(rows)
order = [c for _, c in sorted(zip(labels, cubes))]
grid["x"] = grid.Image.map({c: i for i, c in enumerate(order)})
grid["x2"] = grid.x + 1
ends = np.cumsum([0] + [int((np.asarray(labels) == k).sum()) for k in range(len(STAGES))])
stages = pd.DataFrame({"Stage": STAGES, "start": ends[:-1], "middle": (ends[:-1] + ends[1:]) / 2})
x = alt.X("x:Q", scale=alt.Scale(domain=[0, len(order)], nice=False), axis=None)
cells = alt.Chart(grid).mark_rect(stroke="#e6e6e6", strokeWidth=0.6).encode(
    x=x, x2="x2:Q", y=alt.Y("Method:N", sort=names, title=None, axis=alt.Axis(labelFontSize=13, labelOverlap=False, labelFlush=False)),
    color=alt.Color("Correct runs:Q", scale=alt.Scale(domain=[0, 5, 10], range=SHADES, interpolate="rgb"), legend=alt.Legend(title="Correct runs, of 10", orient="bottom")),
    tooltip=["Image", "Stage", "Method", "Correct runs"])
borders = alt.Chart(stages.iloc[1:]).mark_rule(color="#191919", strokeWidth=1.5).encode(x=alt.X("start:Q", axis=None))
names_on_top = alt.Chart(stages).mark_text(fontSize=13, color="#191919", baseline="bottom").encode(x=alt.X("middle:Q", axis=None), y=alt.value(-6), text="Stage:N")
st.altair_chart((cells + borders + names_on_top).properties(height=250), width="stretch")
total = grid.groupby("Image")["Correct runs"].sum()
caption("Figure 2", "Number of correct runs for each test image. Each column is one image, grouped by its true stage. Dark blue means correct in all ten runs of that version, and white means wrong in all ten.")
st.markdown(f"Of the 78 images, {(total == 40).sum()} were classified correctly in all 40 runs and {(total == 0).sum()} were wrong in all 40. "
            "The images that were wrong in every run were also wrong for Raw, so their errors cannot be explained by compression alone.")

st.header("3. One test image")
a, b = st.columns([1, 2], vertical_alignment="bottom")
sort = a.radio("Order", ["By stage", "Most errors first"], horizontal=True)
choices = order if sort == "By stage" else list(total.sort_values(kind="stable").index)
stage_of = dict(zip(cubes, (STAGES[y] for y in labels)))
cube = b.selectbox("Test image", choices, format_func=lambda k: f"{k}, {stage_of[k]}, correct in {total[k]} of 40 runs")
i = cubes.index(cube)
mean = pd.DataFrame([{"Method": ARMS[k], "Stage": s, "Share": v} for k, p in probs.items() for s, v in zip(STAGES, p[:, i].mean(0))])
base = alt.Chart(mean).encode(x=alt.X("Stage:N", sort=STAGES, title="Predicted stage", axis=alt.Axis(labelAngle=0, labelFlush=False)), y=alt.Y("Method:N", sort=names, title=None, axis=alt.Axis(labelFlush=False)))
cells = base.mark_rect().encode(color=alt.Color("Share:Q", scale=alt.Scale(domain=[0, 0.5, 1], range=SHADES, interpolate="rgb"), legend=None), tooltip=["Method", "Stage", alt.Tooltip("Share:Q", format=".1%")])
text = base.transform_filter("datum.Share >= 0.005").mark_text(fontSize=13).encode(text=alt.Text("Share:Q", format=".0%"), color=alt.condition("datum.Share > 0.6", alt.value("white"), alt.value("#191919")))
st.altair_chart((cells + text).properties(height=220), width="stretch")
caption("Figure 3", f"Mean output of the ten classifiers of each version for image {cube}, whose true stage is {stage_of[cube]}. Similar values for two stages mean that the classifiers did not separate them clearly.")

st.header("4. Confusion between stages")
arm = st.segmented_control("Version shown in Figure 4", names, default="SIREN") or "SIREN"
st.altair_chart(confusion_chart(probs[{v: k for k, v in ARMS.items()}[arm]], np.asarray(labels)), width="stretch")
caption("Figure 4", f"Confusion matrix of the classifiers trained on {arm}, in percent of the images of each true stage, with the ten runs together.")
