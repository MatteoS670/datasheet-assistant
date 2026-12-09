"""Agreement between the LLM judge and your own verdicts.

1. Run `python -m eval.evaluate` (it writes eval/results/review_<tag>.csv).
2. Open the CSV (Excel works), read each answer and put 1 (correct) or 0
   (incorrect) in the `manual_correct` column, for at least 10 rows.
3. Run `python -m eval.agreement` to get the agreement rate and the list of
   disagreements, to report in EVALUATION.md.
"""
import csv
import sys

import config

RESULTS_DIR = config.EVAL_DIR / "results"


def read_reviews() -> list[dict]:
    rows = []
    for path in sorted(RESULTS_DIR.glob("review_*.csv")):
        with open(path, encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f, delimiter=";"):
                if row["manual_correct"].strip() in {"0", "1"} and row["judge_correct"] in {"0", "1"}:
                    row["file"] = path.name
                    rows.append(row)
    return rows


if __name__ == "__main__":
    # Answers contain µ, Ω, ±...: the Windows console (cp1252) cannot print them all.
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    rows = read_reviews()
    if not rows:
        sys.exit("No manual verdict found: fill the manual_correct column of eval/results/review_*.csv.")

    agree = [r for r in rows if r["manual_correct"].strip() == r["judge_correct"]]
    print(f"Checked verdicts: {len(rows)}")
    print(f"Agreement judge / manual verdicts: {len(agree)}/{len(rows)} = {len(agree) / len(rows):.0%}")

    disagreements = [r for r in rows if r not in agree]
    if disagreements:
        print("\nDisagreements:")
        for r in disagreements:
            print(f"- {r['file']} {r['id']}: judge={r['judge_correct']} manual={r['manual_correct'].strip()}"
                  f"\n    Q: {r['question']}\n    A: {r['answer'][:200]}")
