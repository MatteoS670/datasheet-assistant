"""Fill the manual_correct column of the review sheets from the terminal
(no Excel needed).

For each answer it shows the question, the reference, the answer (without its
justification) and where to look in the PDF. The judge's verdict is hidden so
that it does not influence you. Type 1 (correct), 0 (incorrect), s (skip) or
q (quit). The CSV is saved after every answer.

Usage:
    python -m eval.manual_review            # the 12 rows of eval/results/manual_check.md
    python -m eval.manual_review --all      # every row of both sheets
"""
import argparse
import csv
import json
import sys

import config
from eval.evaluate import answer_part

RESULTS_DIR = config.EVAL_DIR / "results"
DEFAULT_ROWS = {
    "docling": ["t04", "t09", "t10", "t13", "t23", "t24", "t25", "t27", "t29"],
    "baseline": ["t06", "t16", "t29"],
}


def read_sheet(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f, delimiter=";")
        return reader.fieldnames, list(reader)


def write_sheet(path, fields, rows):
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, delimiter=";")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser()
    parser.add_argument("--all", action="store_true", help="review every row, not only the 12 selected ones")
    args = parser.parse_args()

    questions = {q["id"]: q for q in json.loads((config.EVAL_DIR / "questions.json").read_text(encoding="utf-8"))}

    for pipeline in ("docling", "baseline"):
        path = RESULTS_DIR / f"review_{pipeline}.csv"
        if not path.exists():
            continue
        fields, rows = read_sheet(path)
        selected = [r for r in rows if args.all or r["id"] in DEFAULT_ROWS[pipeline]]
        for n, row in enumerate(selected, start=1):
            q = questions.get(row["id"], {})
            print("\n" + "=" * 70)
            print(f"[{pipeline} {n}/{len(selected)}] {row['id']}  ->  data/{q.get('component', '?').lower()}.pdf, "
                  f"section: {q.get('source', '?')}")
            print(f"QUESTION : {row['question']}")
            print(f"REFERENCE: {row['reference']}")
            print(f"ANSWER   : {answer_part(row['answer'])}")
            while True:
                choice = input("Correct? 1 = yes, 0 = no, s = skip, q = quit: ").strip().lower()
                if choice in {"0", "1", "s", "q"}:
                    break
            if choice == "q":
                sys.exit("Stopped. Your verdicts so far are saved; run `python -m eval.agreement`.")
            if choice != "s":
                row["manual_correct"] = choice
                write_sheet(path, fields, rows)

    print("\nDone. Now run: python -m eval.agreement")
