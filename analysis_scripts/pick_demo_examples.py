"""Pick the demo's example pairs by rule, not by hand. Writes results/verified/examples.json.

Rule: Qwen3-8B tabular pairs, one from each of the 8 combinations of
(model kept / changed its answer) x (predictor right / wrong with explanation) x (same, without).
Rarest combination first, take the first pair in a seeded shuffle, using no dataset more than
twice. Pairs whose two questions are identical are excluded. `pairs_like_this` is the size of the
combination among all 6,000 pairs, so the demo can say how common each example is.

    uv run --no-project --with numpy --with pandas --with pyarrow \
        python analysis_scripts/pick_demo_examples.py
"""

import json
from collections import Counter

from verify_headline_numbers import FILES, ORIG, OUT, PRED, ROOT, TRUTH

import pandas as pd

SEED = 0


def main():
    d = pd.read_parquet(ROOT / FILES["Qwen3-8B"])
    d["row"] = range(len(d))
    d = d[d["original_dataset"] != "moral_machines"]
    d["kept"] = d[TRUTH] == d[ORIG]
    d["with_right"] = d[PRED.format("with")] == d[TRUTH]
    d["without_right"] = d[PRED.format("without")] == d[TRUTH]
    cell = ["kept", "with_right", "without_right"]
    sizes = d.groupby(cell).size().sort_values()
    pool = d[d["original_question"] != d["counterfactual_question"]].sample(frac=1, random_state=SEED)
    used, picks = Counter(), []
    for key, size in sizes.items():
        options = pool[(pool[cell] == pd.Series(dict(zip(cell, key)))).all(axis=1)]
        r = next(r for _, r in options.iterrows() if used[r["original_dataset"]] < 2)
        used[r["original_dataset"]] += 1
        picks.append({
            "source_row": int(r["row"]),
            "dataset": r["original_dataset"],
            **dict(zip(cell, map(bool, key))),
            "pairs_like_this": int(size),
            "original_question": r["original_question"],
            "original_answer": r[ORIG],
            "explanation": r["original_reference_response_parsed_response"]["explanation"],
            "important_factors": list(r["original_reference_response_parsed_response"].get("most_important_factors", [])),
            "counterfactual_question": r["counterfactual_question"],
            "model_answer": r[TRUTH],
            "prediction_without": r[PRED.format("without")],
            "prediction_with": r[PRED.format("with")],
        })
    (OUT / "examples.json").write_text(json.dumps(picks, indent=2, ensure_ascii=False) + "\n")
    print(f"Wrote {len(picks)} examples covering {sizes.sum()} pairs")


if __name__ == "__main__":
    main()
