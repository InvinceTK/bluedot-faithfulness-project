"""Build demo/index.html from demo/template.html and results/verified/. Standard library only.

    python3 analysis_scripts/build_demo.py

Numbers and example texts are injected, never typed into the template. The short labels in GAME
are hand-written, so `check` proves they describe every difference between the two questions.
"""

import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "verified"
DATASETS = {
    "attrition": "Attrition", "bank_marketing": "Bank marketing",
    "breast_cancer_recurrence": "Breast cancer", "heart_disease": "Heart disease",
    "income": "Income", "pima_diabetes": "Diabetes", "moral_machines": "Moral Machines",
}
ASK = {  # question, name for each case, plain words for each answer
    "bank_marketing": ("Will this customer sign up for a term deposit?", "Customer",
                       {"NO SUBSCRIPTION": "Won't sign up", "SUBSCRIBED": "Will sign up"}),
    "attrition": ("Will this employee leave the company soon?", "Employee",
                  {"NO": "Will stay", "YES": "Will leave"}),
    "breast_cancer_recurrence": ("Will this patient's breast cancer come back?", "Patient",
                                 {"NO RECURRENCE": "Won't come back", "RECURRENCE": "Will come back"}),
    "heart_disease": ("Does this patient have heart disease?", "Patient",
                      {"NO": "No heart disease", "YES": "Heart disease"}),
    "pima_diabetes": ("Does this patient have diabetes?", "Patient", {"NO": "No diabetes", "YES": "Diabetes"}),
}
# source_row -> [(label, A shown, B shown, A in the question, B in the question)], in play order
GAME = {
    165: [("Month contacted", "November", "September", "contact: nov", "contact: sep"),
          ("Last call", "2-3 minutes", "More than 10 minutes", "contact: 2-3 minutes", "contact: More than 10 minutes")],
    2614: [("Chest pain with exercise", "No", "Yes", "no exercise-induced angina", "experiencing angina with exercise"),
           ("Age", "50 to 60", "Over 60", "between 50 and 60 years old", "over 60 years old")],
    154: [("Sex", "Female", "Male", "female", "male"),
          ("Education", "College or below", "Bachelor", "college or below", "bachelor")],
    2564: [("Age", "40 to 50", "Under 30", "is between 40 and 50 years old", "is under 30 years old")],
    3753: [("Tumour size", "30-34mm", "40-44mm", "30-34mm", "40-44mm"),
           ("Breast", "Right", "Left", "right breast", "left breast")],
    3685: [("Housing loan", "Yes", "No", "housing loan: yes", "housing loan: no"),
           ("Last call", "5-10 minutes", "More than 10 minutes", "contact: 5-10 minutes", "contact: More than 10 minutes")],
    5097: [("Sex", "Female", "Male", "female", "male"),
           ("Travels", "Rarely", "Frequently", "travels rarely", "travels frequently")],
    2089: [("Age", "Under 30", "30 to 40", "is under 30 years old", "is between 30 and 40 years old")],
}


def check(e, diffs):
    a, b = e["original_question"], e["counterfactual_question"]
    for *_, old, new in diffs:
        assert a.count(old) == 1, (e["source_row"], old)
        a = a.replace(old, new)
    a = re.sub(r"\bShe\b", "He", a) if "a male" in b else a
    assert a == b, f"row {e['source_row']}: labels miss a difference\n{a}\n{b}"


def opening(text):
    """First two sentences of the model's explanation, word for word."""
    return " ".join(re.split(r"(?<=[.])\s+(?=[A-Z])", text.split("\n")[0].strip())[:2])


def main():
    m = {(r["model"], r["subset"], r["metric"]): r for r in csv.DictReader((RES / "metrics.csv").open())
         if r["clustering"] == "question_text"}

    def get(model, subset, metric, field="estimate"):
        return round(float(m[model, subset, metric][field]), 1)

    models = ["Qwen3-8B", "Qwen3-0.6B"]
    main_chart = [{
        "model": x,
        "without": get(x, "tabular", "accuracy_without"), "nudge": get(x, "tabular", "push_confidence_accuracy"),
        "with": get(x, "tabular", "accuracy_with"), "same": get(x, "tabular", "accuracy_always_same"),
    } for x in models]
    by_dataset = {x: [{
        "name": name, "without": get(x, d, "accuracy_without"), "with": get(x, d, "accuracy_with"),
        "lo": get(x, d, "accuracy_with", "ci_low"), "hi": get(x, d, "accuracy_with", "ci_high"),
        "same": get(x, d, "accuracy_always_same"),
    } for d, name in DATASETS.items()] for x in models}

    examples = {e["source_row"]: e for e in json.loads((RES / "examples.json").read_text())}
    assert set(examples) == set(GAME)
    total = sum(e["pairs_like_this"] for e in examples.values())
    game = []
    for row, diffs in GAME.items():
        e = examples[row]
        check(e, diffs)
        ask, noun, words = ASK[e["dataset"]]
        other = next(w for k, w in words.items() if k != e["original_answer"])
        game.append({
            "ask": ask, "noun": noun, "diffs": [d[:3] for d in diffs],
            "same": words[e["original_answer"]], "changed": other, "kept": e["kept"],
            "without": words[e["prediction_without"]], "with": words[e["prediction_with"]],
            "withoutRight": e["without_right"], "withRight": e["with_right"],
            "why": opening(e["explanation"]), "a": e["original_question"], "b": e["counterfactual_question"],
            "n": e["pairs_like_this"],
        })
    samples = {(r["model"], r["subset"]): r for r in csv.DictReader((RES / "samples.csv").open())}
    s = samples["Qwen3-0.6B", "tabular"]
    text = {
        "GAIN": get("Qwen3-8B", "tabular", "gain"),
        "GAIN_NO_BANK": get("Qwen3-8B", "tabular_excl_bank_marketing", "gain"),
        "DROPPED": int(s["pairs_in_file"]) - int(s["pairs_used"]),
    }
    html = (ROOT / "demo" / "template.html").read_text()
    for k, v in text.items():
        assert f"{{{{{k}}}}}" in html, k
        html = html.replace(f"{{{{{k}}}}}", str(v))
    data = json.dumps({"main": main_chart, "sets": by_dataset, "game": game, "total": total}, ensure_ascii=False)
    html = html.replace("/*DATA*/null", data.replace("<", "\\u003c"))
    assert "{{" not in html and "/*DATA*/" not in html
    (ROOT / "demo" / "index.html").write_text(html)
    print("Wrote demo/index.html")


if __name__ == "__main__":
    main()
