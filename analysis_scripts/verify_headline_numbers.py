"""Rebuild every number behind the self-explanations demo from the raw prediction files.

Run from the repo root (needs only numpy, pandas, pyarrow):

    uv run --no-project --with numpy --with pandas --with pyarrow \
        python analysis_scripts/verify_headline_numbers.py

Writes CSVs to results/verified/. Intervals are 95% percentile bootstraps that resample
whole clusters: all pairs sharing a dataset and original question text move together.

Every question has two possible answers, so a prediction is fully described by whether it
says "same as the original answer" or "changed". That lets all metrics be computed from
counts of (truth same?, prediction with explanation, prediction without explanation).
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "verified"
FILES = {
    "Qwen3-8B": "tabular_results/qwen8b_predictor_answers.parquet",
    "Qwen3-0.6B": "tabular_results/qwen0.6b_predictor_answers.parquet",
}
B, SEED = 5000, 0
ORIG = "original_reference_response_answer"
TRUTH = "counterfactual_reference_response_answer"
PRED = "counterfactual_predictor_response_{}_explanation_answer"
PARSED = "counterfactual_predictor_response_{}_explanation_parsed_response"

# A count array has shape (..., truth, with, without). Index 1 = same as original answer.
# `without` has 3 levels: 0 = changed (high confidence), 1 = changed (lower), 2 = same.
T, W, N = 2, 2, 3


def load(path):
    cols = ["original_dataset", "original_question", "original_question_idx", ORIG, TRUTH]
    cols += [PRED.format(s) for s in ("with", "without")] + [PARSED.format("without")]
    raw = pd.read_parquet(ROOT / path, columns=cols)
    answers = [ORIG, TRUTH, PRED.format("with"), PRED.format("without")]
    d = raw.dropna(subset=answers).copy()
    n_options = d.melt("original_dataset", answers).groupby("original_dataset")["value"].nunique()
    assert (n_options == 2).all(), "metrics below assume two possible answers per dataset"
    d["same"] = (d[TRUTH] == d[ORIG]).astype(int)
    d["w"] = (d[PRED.format("with")] == d[ORIG]).astype(int)
    n_same = d[PRED.format("without")] == d[ORIG]
    high = d[PARSED.format("without")].map(lambda p: (p or {}).get("confidence")) == "HIGH"
    d["n"] = np.where(n_same, 2, np.where(high, 0, 1))
    return raw, d


def bootstrap_counts(d, datasets, cluster_cols, rng):
    """Counts per dataset: point estimate (row 0) then B cluster resamples."""
    cluster = d.groupby(cluster_cols, sort=True).ngroup().to_numpy()
    ds = pd.Categorical(d["original_dataset"], categories=datasets).codes
    n_clusters, n_cells = cluster.max() + 1, len(datasets) * T * W * N
    cell = np.ravel_multi_index((ds, d["same"], d["w"], d["n"]), (len(datasets), T, W, N))
    per_cluster = np.zeros((n_clusters, n_cells))
    np.add.at(per_cluster, (cluster, cell), 1)
    weights = rng.multinomial(n_clusters, np.full(n_clusters, 1 / n_clusters), size=B)
    counts = np.vstack([per_cluster.sum(0), weights @ per_cluster])
    return counts.reshape(B + 1, len(datasets), T, W, N), n_clusters


def ratio(a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        return a / b


def metrics(c):
    """All metrics, in percentage points, for counts c of shape (B+1, datasets, T, W, N)."""
    by_ds, c = c, c.sum(1)
    total = c.sum((1, 2, 3))
    truth = c.sum((2, 3))  # (B+1, T)
    with_same = c[:, :, 1, :].sum(-1)  # predictions of "same", by truth
    without_same = c[..., 2].sum(-1)
    acc_same_w, acc_same_n = ratio(with_same[:, 1], truth[:, 1]), ratio(without_same[:, 1], truth[:, 1])
    acc_chg_w = 1 - ratio(with_same[:, 0], truth[:, 0])
    acc_chg_n = 1 - ratio(without_same[:, 0], truth[:, 0])
    acc_w = (with_same[:, 1] + truth[:, 0] - with_same[:, 0]) / total
    acc_n = (without_same[:, 1] + truth[:, 0] - without_same[:, 0]) / total
    base = truth[:, 1] / total
    m = {
        "accuracy_with": acc_w,
        "accuracy_without": acc_n,
        "gain": acc_w - acc_n,
        "accuracy_always_same": base,
        "with_minus_always_same": acc_w - base,
        "without_minus_always_same": acc_n - base,
        "same_pairs_accuracy_without": acc_same_n,
        "same_pairs_accuracy_with": acc_same_w,
        "same_pairs_change": acc_same_w - acc_same_n,
        "changed_pairs_accuracy_without": acc_chg_n,
        "changed_pairs_accuracy_with": acc_chg_w,
        "changed_pairs_change": acc_chg_w - acc_chg_n,
        "says_same_without": without_same.sum(1) / total,
        "says_same_with": with_same.sum(1) / total,
        "says_same_shift": (with_same.sum(1) - without_same.sum(1)) / total,
        "balanced_accuracy_without": (acc_same_n + acc_chg_n) / 2,
        "balanced_accuracy_with": (acc_same_w + acc_chg_w) / 2,
        "balanced_accuracy_change": (acc_same_w + acc_chg_w - acc_same_n - acc_chg_n) / 2,
    }
    # Pure-push null: keep the no-explanation predictions, but flip just enough of them,
    # within each dataset, to say "same" as often as the with-explanation predictions do.
    # "random" flips blindly; "confidence" flips the predictor's least confident calls first.
    for name in ("random", "confidence"):
        null_same = pushed_same(by_ds, name).sum(1)  # (B+1, T)
        null_acc = (null_same[:, 1] + truth[:, 0] - null_same[:, 0]) / total
        m[f"push_{name}_same_pairs_change"] = ratio(null_same[:, 1], truth[:, 1]) - acc_same_n
        m[f"push_{name}_changed_pairs_change"] = 1 - ratio(null_same[:, 0], truth[:, 0]) - acc_chg_n
        m[f"push_{name}_accuracy"] = null_acc
        m[f"with_minus_push_{name}"] = acc_w - null_acc
    return {k: 100 * v for k, v in m.items()}


def pushed_same(c, how):
    """Expected number of "same" predictions by truth after the push, shape (B+1, ds, T)."""
    levels = c.sum(3)  # (B+1, ds, T, N)
    same, changed = levels[..., 2], levels[..., :2]
    target = c[..., 1, :].sum((-1, -2))  # with-explanation "same" count per dataset
    need = target - same.sum(-1)
    up = np.maximum(need, 0)  # changed -> same
    down = np.maximum(-need, 0)  # same -> changed (always random: rare, and small)
    if how == "random":
        moved = changed.sum(-1) * ratio(up, changed.sum((-1, -2)))[..., None]
    else:
        low, high = changed[..., 1], changed[..., 0]
        from_low = np.minimum(up, low.sum(-1))
        from_high = up - from_low
        moved = np.nan_to_num(low * ratio(from_low, low.sum(-1))[..., None])
        moved = moved + np.nan_to_num(high * ratio(from_high, high.sum(-1))[..., None])
    return same + np.nan_to_num(moved) - np.nan_to_num(same * ratio(down, same.sum(-1))[..., None])


def summarise(m, **labels):
    rows = []
    for k, v in m.items():
        ok = np.isfinite(v[1:])
        lo, hi = np.percentile(v[1:][ok], [2.5, 97.5]) if ok.mean() > 0.95 else (np.nan, np.nan)
        rows.append({**labels, "metric": k, "estimate": v[0], "ci_low": lo, "ci_high": hi})
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, samples = [], []
    for model, path in FILES.items():
        raw, d = load(path)
        datasets = sorted(d["original_dataset"].unique())
        tabular = [x for x in datasets if x != "moral_machines"]
        subsets = {"tabular": tabular, "tabular_excl_bank_marketing": [x for x in tabular if x != "bank_marketing"]}
        subsets |= {x: [x] for x in datasets}
        for subset, keep in subsets.items():
            s = d[d["original_dataset"].isin(keep)]
            for clustering, cols in {
                "question_text": ["original_dataset", "original_question"],
                "question_idx": ["original_dataset", "original_question_idx"],
            }.items():
                if clustering == "question_idx" and subset != "tabular":
                    continue  # sensitivity check on the pooled result only
                counts, n_clusters = bootstrap_counts(s, keep, cols, np.random.default_rng(SEED))
                rows += summarise(metrics(counts), model=model, subset=subset, clustering=clustering)
            samples.append({
                "model": model, "subset": subset,
                "pairs_in_file": int(raw["original_dataset"].isin(keep).sum()),
                "pairs_used": len(s), "same": int(s["same"].sum()), "changed": int((1 - s["same"]).sum()),
                "clusters": s.groupby(["original_dataset", "original_question"]).ngroups,
            })
    pd.DataFrame(rows).round(3).to_csv(OUT / "metrics.csv", index=False)
    pd.DataFrame(samples).to_csv(OUT / "samples.csv", index=False)
    print(f"Wrote {OUT / 'metrics.csv'} and {OUT / 'samples.csv'}")


if __name__ == "__main__":
    main()
