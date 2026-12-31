# Stage 1: verified numbers

Rebuild from the repo root:

```bash
uv run --no-project --with numpy --with pandas --with pyarrow python analysis_scripts/verify_headline_numbers.py
```

- `metrics.csv`: every metric, in percentage points, with 95% intervals (5,000 bootstrap resamples, clustered by dataset and original question text)
- `samples.csv`: pairs and clusters behind each row

## Findings (six tabular datasets, predictor gpt-oss-20b)

| | Qwen3-8B | Qwen3-0.6B |
| --- | --- | --- |
| Accuracy without explanation | 66.0 | 63.5 |
| Accuracy with explanation | 78.3 | 65.9 |
| Gain | +12.4 [11.0, 13.8] | +2.4 [1.1, 3.8] |
| Always guessing "same answer" | 77.3 | 74.9 |
| With explanation, minus always "same" | +1.0 [-0.6, 2.6] | -9.0 [-10.7, -7.4] |
| Change on pairs whose answer stays the same | +20.3 [18.7, 21.9] | +10.1 [8.6, 11.6] |
| Change on pairs whose answer changes | -14.6 [-17.0, -12.3] | -20.4 [-23.2, -17.5] |
| How often the predictor says "same" | 52.9 -> 71.9 | 59.7 -> 72.3 |
| With explanation, minus a random push | +5.2 [4.3, 6.0] | -0.7 [-1.6, 0.3] |
| With explanation, minus a confidence-ordered push | +3.5 [2.7, 4.3] | -1.0 [-1.9, -0.1] |

**Same-answer test.** The push baseline takes the no-explanation predictions and flips just enough of
them, within each dataset, to say "same" as often as the with-explanation predictions do. It uses no
explanation content. For Qwen3-0.6B it accounts for the whole gain. For Qwen3-8B it accounts for
7.2 to 8.9 of the 12.4 points, and explanations beat it by the remaining 3.5 to 5.2.

**Bank marketing matters.** Qwen3-8B gives the same answer on 998 of its 1,000 pairs. Without that
dataset the gain is +8.7 [7.2, 10.1], and explanations beat always "same" by +4.2 [2.4, 5.9].

## Limits

- 269 Qwen3-0.6B pairs have no counterfactual reference answer and are dropped (132 tabular, 137 Moral Machines).
- The COMPAS predictor answers are not in the repo, so its +6.3 [3.3, 9.0] is copied from `results/q4bcompas1000/`, not recomputed.
- The push test shows what a shift towards "same" could explain. It does not show why the predictor shifted.
