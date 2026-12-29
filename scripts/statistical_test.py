"""Statistical comparison of the four datasets, as written in Chapter 3.

Friedman test on the test macro F1-score per cube, four datasets, the ten seeds as blocks, level 0.05.
If it is significant, two-sided exact Wilcoxon signed-rank tests on all six pairs with Holm correction.
The Friedman p-value uses the chi-square approximation. All settings were fixed before the test was run.

Reads   results/04_classify/classify_runs.csv
Writes  results/04d_statistical_test/friedman.json, ranks.csv and, if the Friedman test is significant, wilcoxon_holm.csv

Run from anywhere:  python scripts/statistical_test.py
"""
import hashlib
import json
from itertools import combinations
from pathlib import Path

import pandas as pd
import scipy
from scipy.stats import friedmanchisquare, wilcoxon

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results" / "04_classify" / "classify_runs.csv"
OUT = ROOT / "results" / "04d_statistical_test"
METRIC = "test_cube_macro_f1"
DATASETS = ["raw", "siren", "pca", "jpeg_q17"]
SEEDS = list(range(10))
ALPHA = 0.05


def holm(p):
    """Holm adjusted p-values, in the order given."""
    order = sorted(range(len(p)), key=lambda i: p[i])
    adjusted, running = [0.0] * len(p), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adjusted[i] = running
    return adjusted


def main():
    runs = pd.read_csv(RUNS)
    scores = runs.pivot(index="seed", columns="dataset", values=METRIC)
    assert sorted(scores.columns) == sorted(DATASETS) and list(scores.index) == SEEDS
    scores = scores[DATASETS]
    assert not scores.isna().any().any()

    OUT.mkdir(parents=True, exist_ok=True)
    ranks = scores.rank(axis=1)                      # 1 is the lowest score of a seed, 4 the highest
    summary = pd.DataFrame({"mean": scores.mean(), "sd": scores.std(), "mean_rank": ranks.mean()})
    summary.to_csv(OUT / "ranks.csv", index_label="dataset")
    print(summary.round(4).to_string(), "\n")

    stat, p = friedmanchisquare(*[scores[d] for d in DATASETS])
    significant = bool(p < ALPHA)
    result = {"metric": METRIC, "datasets": DATASETS, "blocks": len(scores), "alpha": ALPHA,
              "statistic": float(stat), "df": len(DATASETS) - 1, "p_value": float(p),
              "p_value_method": "chi-square approximation", "significant": significant,
              "scipy": scipy.__version__, "runs_sha256": hashlib.sha256(RUNS.read_bytes()).hexdigest()}
    (OUT / "friedman.json").write_text(json.dumps(result, indent=1) + "\n")
    print(f"Friedman: chi-square {stat:.4f}, df {len(DATASETS) - 1}, p {p:.6f}, significant at {ALPHA}: {significant}\n")

    if not significant:
        print("No pairwise tests, because the Friedman test is not significant.")
        return
    rows = []
    for a, b in combinations(DATASETS, 2):
        d = scores[a] - scores[b]
        assert (d != 0).all() and d.abs().round(12).is_unique      # needed for the exact p-value
        w = wilcoxon(d, alternative="two-sided", method="exact")
        rows.append({"a": a, "b": b, "mean_difference": d.mean(), "seeds_a_higher": int((d > 0).sum()),
                     "w_statistic": w.statistic, "p_exact": w.pvalue})
    table = pd.DataFrame(rows)
    table["p_holm"] = holm(list(table["p_exact"]))
    table["significant"] = table["p_holm"] < ALPHA
    table.to_csv(OUT / "wilcoxon_holm.csv", index=False)
    print(table.round(6).to_string(index=False))


if __name__ == "__main__":
    main()
