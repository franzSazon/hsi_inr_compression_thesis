import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from common import ARMS, STAGES, color_scale, confusion_chart, own_predictions, read_csv

st.title("Classification")
st.markdown("Each method has its own classifiers, trained and tested on images compressed the same way. Ten training runs per method, 78 test images.")

runs = read_csv("results/04_classify/classify_runs.csv")
runs["Method"] = runs.dataset.map(ARMS)
names = list(ARMS.values())
MEASURES = {"Macro F1": "macro_f1", "Accuracy": "accuracy", "Precision": "precision", "Recall": "recall", "Top-2 accuracy": "top2_accuracy", "ROC AUC": "roc_auc"}
left, right = st.columns([1, 1.25], gap="large")
with left:
    label = st.selectbox("Measure", list(MEASURES))
    column = f"test_cube_{MEASURES[label]}"
    base = alt.Chart(runs).encode(x=alt.X("Method:N", sort=names, title=None, axis=alt.Axis(labelAngle=0, labelFontSize=13)))
    dots = base.mark_circle(size=70, opacity=0.65).encode(y=alt.Y(f"{column}:Q", title=label, scale=alt.Scale(zero=False)), xOffset="seed:N", color=alt.Color("Method:N", scale=color_scale(names), legend=None),
                                                         tooltip=["Method", "seed", alt.Tooltip(f"{column}:Q", title=label, format=".3f")])
    mean = base.mark_tick(color="#191919", thickness=3, size=60).encode(y=f"mean({column}):Q", tooltip=["Method", alt.Tooltip(f"mean({column}):Q", title="Mean", format=".3f")])
    st.altair_chart((dots + mean).properties(height=330), width="stretch")
    st.caption("One dot per training run. The black line is the mean. The vertical axis does not start at 0.")
with right:
    st.markdown("**Mean and standard deviation of the ten runs**")
    g = runs.groupby("Method", sort=False)
    st.table(pd.DataFrame({k: g[f"test_cube_{m}"].agg(lambda x: f"{x.mean():.3f} ± {x.std():.3f}") for k, m in MEASURES.items()}).rename_axis(None).T)
    st.markdown("Raw, SIREN and JPEG are close to each other, and PCA has the highest mean. The runs differ only in their random start, on one fixed split, so this is a description and not a statistical test.")

st.subheader("Every test image")
probs, cubes, labels = own_predictions()
rows = []
for arm, p in probs.items():
    right_share = (p.argmax(2) == labels).mean(0)
    rows += [{"Method": ARMS[arm], "Image": c, "Stage": STAGES[y], "Runs right": int(round(10 * s))} for c, y, s in zip(cubes, labels, right_share)]
grid = pd.DataFrame(rows)
order = [c for _, c in sorted(zip(labels, cubes))]
grid["x"] = grid.Image.map({c: i for i, c in enumerate(order)})
grid["x2"] = grid.x + 1
ends = np.cumsum([0] + [int((np.asarray(labels) == k).sum()) for k in range(len(STAGES))])
stages = pd.DataFrame({"Stage": STAGES, "start": ends[:-1], "middle": (ends[:-1] + ends[1:]) / 2})
x = alt.X("x:Q", scale=alt.Scale(domain=[0, len(order)], nice=False), axis=None)
cells = alt.Chart(grid).mark_rect(stroke="#e6e6e6", strokeWidth=0.6).encode(
    x=x, x2="x2:Q", y=alt.Y("Method:N", sort=names, title=None, axis=alt.Axis(labelFontSize=13, labelOverlap=False)),
    color=alt.Color("Runs right:Q", scale=alt.Scale(domain=[0, 5, 10], range=["#ffffff", "#84b9f3", "#0e3d7e"], interpolate="rgb"), legend=alt.Legend(title="Runs right, of 10", orient="bottom")),
    tooltip=["Image", "Stage", "Method", "Runs right"])
borders = alt.Chart(stages.iloc[1:]).mark_rule(color="#191919", strokeWidth=1.5).encode(x=alt.X("start:Q", axis=None))
names_on_top = alt.Chart(stages).mark_text(fontSize=13, color="#191919", baseline="bottom").encode(x=alt.X("middle:Q", axis=None), y=alt.value(-6), text="Stage:N")
st.caption("One column per test image. Dark means right in all ten runs of that method, white means wrong in all ten. Point at a cell for the image name.")
st.altair_chart((cells + borders + names_on_top).properties(height=250), width="stretch")
total = grid.groupby("Image")["Runs right"].sum()
st.markdown(f"{(total == 40).sum()} of the 78 images are right in all 40 runs and {(total == 0).sum()} are wrong in all 40. "
            "Some images fail with every method, which suggests that part of the error does not come from the compression.")

st.subheader("Look at one image")
a, b = st.columns([1, 2], gap="large")
with a:
    sort = st.radio("Order", ["By stage", "Hardest first"], horizontal=True)
    choices = order if sort == "By stage" else list(total.sort_values(kind="stable").index)
    stage_of = dict(zip(cubes, (STAGES[y] for y in labels)))
    cube = st.selectbox("Test image", choices, format_func=lambda k: f"{k}, {stage_of[k]}, right in {total[k]} of 40 runs")
    st.metric("True stage", stage_of[cube])
with b:
    i = cubes.index(cube)
    mean = pd.DataFrame([{"Method": ARMS[k], "Stage": s, "Share": v} for k, p in probs.items() for s, v in zip(STAGES, p[:, i].mean(0))])
    base = alt.Chart(mean).encode(x=alt.X("Stage:N", sort=STAGES, title=None, axis=alt.Axis(labelAngle=0)), y=alt.Y("Method:N", sort=names, title=None))
    cells = base.mark_rect().encode(color=alt.Color("Share:Q", scale=alt.Scale(domain=[0, 0.5, 1], range=["#ffffff", "#84b9f3", "#0e3d7e"], interpolate="rgb"), legend=None), tooltip=["Method", "Stage", alt.Tooltip("Share:Q", format=".1%")])
    text = base.transform_filter("datum.Share >= 0.005").mark_text(fontSize=13).encode(text=alt.Text("Share:Q", format=".0%"), color=alt.condition("datum.Share > 0.6", alt.value("white"), alt.value("#191919")))
    st.altair_chart((cells + text).properties(height=200), width="stretch")
    st.caption("Mean output of the ten classifiers of each method. An even split between two stages means the classifiers are unsure.")

st.subheader("Which stages are mixed up")
arm = st.segmented_control("Method", names, default="SIREN") or "SIREN"
st.altair_chart(confusion_chart(probs[{v: k for k, v in ARMS.items()}[arm]], np.asarray(labels)), width="stretch")
st.caption("Percent of the images of each true stage, all ten runs together.")
