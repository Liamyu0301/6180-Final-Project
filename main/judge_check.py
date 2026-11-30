"""Compare hand labels with the LLM judge on the 50-answer sheet. Writes main/results/judge_check.json.

  python main/judge_check.py

Reads main/judge_check_conv30.csv (the sheet, verdict hidden), main/judge_check_conv30_labels.csv
(one annotator's labels; an empty label means the row was not labelled) and the judge's verdicts in
main/results/judgments.jsonl. No model calls.
"""
import csv
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def rows(name):
    with open(HERE / name, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def wilson(k, n, z=1.96):
    p = k / n
    mid = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(100 * (mid - half), 1), round(100 * (mid + half), 1)]


def main():
    judge = {}
    for line in open(HERE / "results" / "judgments.jsonl", encoding="utf-8"):
        d = json.loads(line)
        judge[(d["conv"], d["cond"], d["qid"])] = "CORRECT" if d["correct"] else "WRONG"
    answer = {(r["conversation"], r["condition"], int(r["qid"])): r["model_answer"].strip()
              for r in rows("judge_check_conv30.csv")}

    pairs, disagreements, unlabelled = [], [], []
    for r in rows("judge_check_conv30_labels.csv"):
        key = (r["conversation"], r["condition"], int(r["qid"]))
        if not r["human_label"]:
            unlabelled.append(list(key))
            continue
        pairs.append((r["human_label"], judge[key], answer[key]))
        if r["human_label"] != judge[key]:
            disagreements.append({"conv": key[0], "cond": key[1], "qid": key[2],
                                  "human": r["human_label"], "judge": judge[key]})

    n = len(pairs)
    table = {"%s_%s" % (h, j): sum(1 for a, b, _ in pairs if (a, b) == (h, j))
             for h in ("CORRECT", "WRONG") for j in ("CORRECT", "WRONG")}       # human_judge
    agree = table["CORRECT_CORRECT"] + table["WRONG_WRONG"]
    ph = (table["CORRECT_CORRECT"] + table["CORRECT_WRONG"]) / n
    pj = (table["CORRECT_CORRECT"] + table["WRONG_CORRECT"]) / n
    chance = ph * pj + (1 - ph) * (1 - pj)
    real = [(h, j) for h, j, a in pairs if a != "UNKNOWN"]          # an UNKNOWN answer is wrong by rule
    real_agree = sum(1 for h, j in real if h == j)

    out = {"labelled": n, "unlabelled": unlabelled, "agree": agree,
           "agreement_pct": round(100 * agree / n, 1), "wilson_95": wilson(agree, n),
           "cohen_kappa": round((agree / n - chance) / (1 - chance), 3),
           "human_judge_counts": table,
           "answers_other_than_UNKNOWN": {"labelled": len(real), "agree": real_agree,
                                          "agreement_pct": round(100 * real_agree / len(real), 1)},
           "disagreements": disagreements}
    (HERE / "results" / "judge_check.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
