"""Sanity check of eval/questions.json against the parsed datasheets.

For every answerable question, count the chunks of each pipeline that would
count as a retrieval "hit" (right component + all expected keywords). A
question with 0 relevant chunks in a pipeline is either impossible for that
pipeline (worth reporting: the parser lost the information) or has badly
chosen keywords (fix them).

Usage:
    python -m eval.check_questions
"""
import json
from collections import Counter

import config
from eval.evaluate import is_hit


def main() -> None:
    from src.ingest_baseline import load_baseline_documents
    from src.ingest_docling import load_docling_documents

    questions = json.loads((config.EVAL_DIR / "questions.json").read_text(encoding="utf-8"))
    ids = [q["id"] for q in questions]
    duplicates = [i for i, n in Counter(ids).items() if n > 1]
    if duplicates:
        print(f"Duplicate ids: {duplicates}")

    chunks = {"baseline": load_baseline_documents(), "docling": load_docling_documents()}
    print(f"\n{'id':5} {'split':5} {'type':13} {'baseline':>8} {'docling':>8}  question")
    problems = 0
    for q in questions:
        if not q["expected_keywords"]:
            print(f"{q['id']:5} {q['split']:5} {q['type']:13} {'-':>8} {'-':>8}  {q['question'][:60]}")
            continue
        counts = {p: sum(is_hit(d, q) for d in docs) for p, docs in chunks.items()}
        flag = "  <-- no relevant chunk" if 0 in counts.values() else ""
        problems += bool(flag)
        print(f"{q['id']:5} {q['split']:5} {q['type']:13} {counts['baseline']:>8} {counts['docling']:>8}"
              f"  {q['question'][:60]}{flag}")

    splits = Counter(q.get("split", "test") for q in questions)
    print(f"\n{len(questions)} questions ({dict(splits)}), {problems} without a relevant chunk in a pipeline.")


if __name__ == "__main__":
    main()
