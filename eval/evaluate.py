"""Evaluation: baseline (PyPDF) vs Docling.

Metrics (computed on the TEST split by default; the dev split is the one used
while tuning prompts and chunking, so it is kept out of the reported numbers):
  * Retrieval Hit Rate@k : is a relevant chunk in the top-k? (+ MRR)
  * Answer Correctness   : is the generated answer correct? (LLM judge,
                           checked by hand afterwards, see eval/agreement.py)
  * Latency              : median and p95 of retrieval, generation and total time
  * Cost                 : 0 (local models), the hardware is reported instead
All metrics are also given per question type: "table", "text" and
"unanswerable" (the right answer is "not found").

Usage:
    python -m eval.evaluate                          # test split, both pipelines
    python -m eval.evaluate --retrieval-only         # fast: no LLM call
    python -m eval.evaluate --pipeline docling --model llama3.2:3b   # LLM comparison
    python -m eval.evaluate --split dev --ids d01 d02
    python -m eval.evaluate --resume                 # continue an interrupted run
    python -m eval.evaluate --rejudge                # grade saved answers again (judge changed)

Outputs (eval/results/), <tag> = pipeline[_model]:
    results_<tag>.json   one row per question (answer, verdict, timings, retrieved chunks)
    review_<tag>.csv     sheet to check the judge by hand (fill the manual_correct column)
    summary[_<model>].md tables ready to paste in EVALUATION.md
"""
import argparse
import csv
import json
import platform
import re
import time

import pandas as pd

import config
from src.rag import LLMUnavailableError, answer_question, check_ollama, get_llm, invoke_llm, retrieve

QUESTIONS_FILE = config.EVAL_DIR / "questions.json"
RESULTS_DIR = config.EVAL_DIR / "results"


def load_questions(split: str = "test", ids: list[str] | None = None) -> list[dict]:
    questions = json.loads(QUESTIONS_FILE.read_text(encoding="utf-8"))
    if split != "all":
        questions = [q for q in questions if q.get("split", "test") == split]
    if ids:
        questions = [q for q in questions if q["id"] in ids]
    return questions


# ---------------------------------------------------------------------------
# 1. Retrieval hit
# ---------------------------------------------------------------------------
def normalize(text: str) -> str:
    """Lower case, unify look-alike characters and collapse whitespace, so that
    a keyword split over two lines by PyPDF ("Supply\\nvoltage") still matches."""
    text = text.lower()
    for src, dst in {"–": "-", "−": "-", "—": "-", "µ": "μ", "Ω": "ω"}.items():
        text = text.replace(src, dst)
    return re.sub(r"\s+", " ", text)


def is_hit(doc, item: dict) -> bool:
    """A chunk is a "hit" if it comes from the expected component AND contains
    every expected keyword (case-insensitive). If the question gives a page,
    the chunk must also come from that page."""
    if not item["expected_keywords"]:
        return False  # unanswerable question: no chunk is relevant
    if doc.metadata.get("component") != item["component"].upper():
        return False
    if item.get("page") and doc.metadata.get("page") != item["page"]:
        return False
    content = normalize(doc.page_content)
    return all(normalize(kw) in content for kw in item["expected_keywords"])


def first_hit_rank(docs, item: dict) -> int | None:
    """1-based rank of the first relevant chunk, or None if none is relevant."""
    return next((rank for rank, d in enumerate(docs, start=1) if is_hit(d, item)), None)


# ---------------------------------------------------------------------------
# 2. LLM judge
# ---------------------------------------------------------------------------
JUDGE_PROMPT = """You are grading an answer about an electronic component datasheet.
The REFERENCE answer is the ground truth. Do not use your own knowledge.

Question: {question}
Reference answer: {reference}
Candidate answer: {candidate}

Rules:
- The candidate is CORRECT if its main value(s) match the reference (same
  number and unit). Giving only the typical or only the maximum value of a
  reference "typical / maximum" pair is acceptable; extra correct details too.
- A different number (e.g. 26 V instead of 6 V, 20 V instead of 25 V) is INCORRECT.
- If the reference says the information is not available, the candidate is
  CORRECT only if it also says it was not found (and does not invent a value).
- Otherwise, a candidate that says the information was not found is INCORRECT.

Answer in exactly three lines:
Reference value: <the value(s) in the reference>
Candidate value: <the value(s) in the candidate, or "not found">
VERDICT: CORRECT or VERDICT: INCORRECT"""

NOT_FOUND = "not found in the datasheets"  # the exact phrase required by the system prompt
_VERDICT = re.compile(r"VERDICT:\s*\**\s*(INCORRECT|CORRECT)", re.IGNORECASE)


def answer_part(answer: str) -> str:
    """The answer without the justification that follows it.

    The assistant writes the answer first, then a blank line and a
    justification. An 8B judge reading the justification ("the datasheet
    states...") tends to be convinced by it and to grade every answer CORRECT,
    so only the first paragraph is graded.
    """
    return answer.strip().split("\n\n")[0].strip()


def judge(question: str, reference: str, candidate: str) -> tuple[bool, str]:
    """Ask the judge LLM whether the candidate answer matches the reference.

    Returns (verdict, judge reply). The judge first writes both values, then
    the verdict: comparing explicitly is far more reliable with a small model
    than a one-word reply. The judge model is fixed (config.JUDGE_MODEL) so
    that answers produced by different LLMs are graded the same way. It still
    makes mistakes: the review CSV is there to check its verdicts by hand
    (eval/agreement.py).
    """
    # "Not found" answers are graded by a fixed rule, not by the LLM: the 8B
    # judge graded "Not found in the datasheets." CORRECT against references
    # that do give a value.
    ref_not_found = reference.strip().lower().startswith("not found")
    if NOT_FOUND in candidate.lower():
        return ref_not_found, "rule: the candidate says not found"
    if ref_not_found:
        return False, "rule: the reference says not found, the candidate gives an answer"

    prompt = JUDGE_PROMPT.format(question=question, reference=reference,
                                 candidate=answer_part(candidate))
    reply = invoke_llm(get_llm(config.JUDGE_MODEL), prompt, config.JUDGE_MODEL).content.strip()
    verdicts = _VERDICT.findall(reply)
    # No parsable verdict counts as INCORRECT (and is visible in the reply).
    return bool(verdicts) and verdicts[-1].upper() == "CORRECT", reply


# ---------------------------------------------------------------------------
# 3. Evaluation loop
# ---------------------------------------------------------------------------
def evaluate(pipeline: str, k: int, questions: list[dict], retrieval_only: bool = False,
             model: str | None = None, out_path=None, resume: bool = False) -> list[dict]:
    """Evaluate one pipeline. If `out_path` is given, the results are saved
    after EVERY question, and `resume` skips the questions already in that file
    (a full run takes about an hour per pipeline on CPU: an interruption should
    not lose the work done)."""
    rows = []
    if resume and out_path and out_path.exists():
        rows = json.loads(out_path.read_text(encoding="utf-8"))
        print(f"[{pipeline}] resuming: {len(rows)} questions already done")
    done = {r["id"] for r in rows}

    # Warm-up: load the embedding model and open the collection before timing,
    # otherwise the first question's latency includes several seconds of loading.
    retrieve("warm-up", pipeline, 1)

    for item in questions:
        if item["id"] in done:
            continue
        if retrieval_only:
            start = time.perf_counter()
            docs = retrieve(item["question"], pipeline, k)
            timings = {"retrieval_s": time.perf_counter() - start, "generation_s": None}
            answer, correct, judge_reply = None, None, None
        else:
            result = answer_question(item["question"], pipeline=pipeline, k=k, model=model)
            docs, answer, timings = result["sources"], result["answer"], result["timings"]
            correct, judge_reply = judge(item["question"], item["answer"], answer)

        answerable = bool(item["expected_keywords"])
        hit_rank = first_hit_rank(docs, item) if answerable else None
        total = timings["retrieval_s"] + (timings["generation_s"] or 0)
        rows.append({
            "id": item["id"],
            "component": item["component"],
            "type": item.get("type", "text"),
            "question": item["question"],
            "reference": item["answer"],
            "answer": answer,
            "hit": (hit_rank is not None) if answerable else None,
            "hit_rank": hit_rank,
            "reciprocal_rank": (1 / hit_rank if hit_rank else 0.0) if answerable else None,
            "correct": correct,
            "judge_reply": judge_reply,
            "retrieval_s": round(timings["retrieval_s"], 3),
            "generation_s": round(timings["generation_s"], 2) if timings["generation_s"] is not None else None,
            "total_s": round(total, 2),
            "retrieved": [
                {"component": d.metadata.get("component"), "page": d.metadata.get("page"),
                 "chunk_type": d.metadata.get("chunk_type"), "section": d.metadata.get("section"),
                 "hit": is_hit(d, item)}
                for d in docs
            ],
        })
        print(f"[{pipeline}] {item['id']}: hit_rank={hit_rank} correct={correct} "
              f"({rows[-1]['total_s']}s)", flush=True)
        if out_path:
            out_path.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")

    order = {q["id"]: i for i, q in enumerate(questions)}
    rows.sort(key=lambda r: order.get(r["id"], len(order)))
    return rows


def rejudge(rows: list[dict], out_path=None) -> list[dict]:
    """Grade the saved answers again with the current judge, without
    generating them again (generation is the slow part: ~2 min per question
    on CPU, judging ~10 s). Saves after every question, like evaluate()."""
    for i, r in enumerate(rows, start=1):
        if r.get("answer") is None:
            continue  # retrieval-only row: nothing to grade
        r["correct"], r["judge_reply"] = judge(r["question"], r["reference"], r["answer"])
        print(f"  {r['id']}: correct={r['correct']} ({i}/{len(rows)})", flush=True)
        if out_path:
            out_path.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    return rows


def write_review_sheet(rows: list[dict], path) -> None:
    """CSV to check the judge by hand: fill manual_correct with 1 or 0."""
    with open(path, "w", newline="", encoding="utf-8-sig") as f:  # utf-8-sig: opens cleanly in Excel
        writer = csv.writer(f, delimiter=";")
        writer.writerow(["id", "type", "question", "reference", "answer", "judge_correct",
                         "manual_correct", "judge_reply"])
        for r in rows:
            writer.writerow([r["id"], r["type"], r["question"], r["reference"], r["answer"],
                             "" if r["correct"] is None else int(r["correct"]), "",
                             r.get("judge_reply") or ""])


# ---------------------------------------------------------------------------
# 4. Summary
# ---------------------------------------------------------------------------
def _pct(series: pd.Series) -> str:
    series = series.dropna()
    if series.empty:
        return "n/a"
    return f"{series.mean():.0%} ({int(series.sum())}/{len(series)})"


def _seconds(series: pd.Series, q: float) -> str:
    series = series.dropna()
    return "n/a" if series.empty else f"{series.quantile(q):.2f}"


def summarize(all_rows: dict[str, list[dict]], k: int, model: str) -> str:
    """Markdown tables: retrieval, correctness and latency, one line per pipeline."""
    lines = [
        f"Test split, top-k = {k}, LLM = `{model}`, judge = `{config.JUDGE_MODEL}`, "
        f"embeddings = `{config.EMBEDDING_MODEL}`.",
        f"Hardware: {platform.processor() or platform.machine()} ({platform.system()}), CPU only. "
        "Cost: 0 (all models run locally).",
        "",
        "**Retrieval** (answerable questions only)",
        "",
        "| Pipeline | Hit Rate@k (all) | Hit Rate@k (tables) | Hit Rate@k (text) | MRR |",
        "|---|---|---|---|---|",
    ]
    frames = {p: pd.DataFrame(rows) for p, rows in all_rows.items()}
    for p, df in frames.items():
        ans = df[df["type"] != "unanswerable"]
        lines.append(
            f"| {p} | {_pct(ans['hit'].astype('float'))} | {_pct(ans[ans['type'] == 'table']['hit'].astype('float'))} "
            f"| {_pct(ans[ans['type'] == 'text']['hit'].astype('float'))} | {ans['reciprocal_rank'].mean():.2f} |"
        )

    if any(df["correct"].notna().any() for df in frames.values()):
        lines += [
            "",
            "**Answer correctness** (LLM judge)",
            "",
            "| Pipeline | All | Tables | Text | Unanswerable |",
            "|---|---|---|---|---|",
        ]
        for p, df in frames.items():
            c = df["correct"].astype("float")
            lines.append(
                f"| {p} | {_pct(c)} | {_pct(c[df['type'] == 'table'])} | {_pct(c[df['type'] == 'text'])} "
                f"| {_pct(c[df['type'] == 'unanswerable'])} |"
            )

    lines += [
        "",
        "**Latency** (seconds)",
        "",
        "| Pipeline | Retrieval p50 | Retrieval p95 | Generation p50 | Generation p95 | Total p50 | Total p95 |",
        "|---|---|---|---|---|---|---|",
    ]
    for p, df in frames.items():
        gen = df["generation_s"].astype("float")
        lines.append(
            f"| {p} | {_seconds(df['retrieval_s'], .5)} | {_seconds(df['retrieval_s'], .95)} "
            f"| {_seconds(gen, .5)} | {_seconds(gen, .95)} "
            f"| {_seconds(df['total_s'], .5)} | {_seconds(df['total_s'], .95)} |"
        )

    summary = "\n".join(lines)
    print("\n" + summary)
    return summary


def _tag(model: str | None) -> str:
    return "" if not model else "_" + re.sub(r"[^A-Za-z0-9.-]+", "-", model)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pipeline", choices=["baseline", "docling", "all"], default="all")
    parser.add_argument("-k", type=int, default=config.TOP_K)
    parser.add_argument("--split", choices=["test", "dev", "all"], default="test")
    parser.add_argument("--retrieval-only", action="store_true", help="skip generation and judging")
    parser.add_argument("--model", help=f"answering LLM (default: {config.OLLAMA_MODEL})")
    parser.add_argument("--ids", nargs="*", help="only evaluate these question ids")
    parser.add_argument("--resume", action="store_true",
                        help="continue an interrupted run: skip the questions already in the results file")
    parser.add_argument("--rejudge", action="store_true",
                        help="grade the saved answers again (after a judge change), without generating them again")
    args = parser.parse_args()

    questions = load_questions(args.split, args.ids)
    if not questions:
        raise SystemExit("No question selected: check --split / --ids.")

    if not args.retrieval_only:
        # Fail now rather than after the first question if Ollama is not usable.
        try:
            check_ollama(args.model or config.OLLAMA_MODEL, config.JUDGE_MODEL)
        except LLMUnavailableError as exc:
            raise SystemExit(f"Error: {exc}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pipelines = ["baseline", "docling"] if args.pipeline == "all" else [args.pipeline]
    tag = _tag(args.model) + ("_retrieval" if args.retrieval_only else "")
    all_rows = {}
    for p in pipelines:
        out = RESULTS_DIR / f"results_{p}{tag}.json"
        try:
            if args.rejudge:
                if not out.exists():
                    raise SystemExit(f"Error: {out} not found: run the evaluation first.")
                print(f"[{p}] re-judging {out}")
                wanted = {q["id"] for q in questions}
                rows = [r for r in json.loads(out.read_text(encoding="utf-8")) if r["id"] in wanted]
                all_rows[p] = rejudge(rows, out_path=out)
            else:
                all_rows[p] = evaluate(p, args.k, questions, args.retrieval_only, args.model,
                                       out_path=out, resume=args.resume)
        except LLMUnavailableError as exc:
            raise SystemExit(f"Error: {exc}\nPartial results are saved in {out}; "
                             "rerun the same command with --resume to continue.")
        print(f"-> {out}")
        if not args.retrieval_only:
            review = RESULTS_DIR / f"review_{p}{tag}.csv"
            write_review_sheet(all_rows[p], review)
            print(f"-> {review}")

    summary = summarize(all_rows, args.k, args.model or config.OLLAMA_MODEL)
    out = RESULTS_DIR / f"summary{tag}.md"
    out.write_text(summary + "\n", encoding="utf-8")
    print(f"-> {out}")
