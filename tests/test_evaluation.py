"""Tests of the evaluation helpers and of the test set itself."""
import json

from langchain_core.documents import Document

import config
import eval.evaluate as evaluate
from eval.evaluate import answer_part, first_hit_rank, is_hit, normalize

QUESTIONS = json.loads((config.EVAL_DIR / "questions.json").read_text(encoding="utf-8"))


def _doc(text, component="NE555"):
    return Document(page_content=text, metadata={"component": component, "page": 1})


def test_normalize_handles_line_breaks_and_lookalike_characters():
    assert normalize("Supply\n  Voltage – 5 µA") == "supply voltage - 5 μa"


def test_is_hit_needs_component_and_all_keywords():
    item = {"component": "NE555", "expected_keywords": ["absolute maximum", "18"], "page": None}
    assert is_hit(_doc("Absolute Maximum Ratings | VCC | 18 | V"), item)
    assert not is_hit(_doc("Absolute Maximum Ratings | VCC | 16 | V"), item)          # keyword missing
    assert not is_hit(_doc("Absolute Maximum Ratings | 18", component="LM317"), item)  # wrong component


def test_unanswerable_question_has_no_hit():
    item = {"component": "LM317", "expected_keywords": [], "page": None}
    assert not is_hit(_doc("anything", component="LM317"), item)


def test_first_hit_rank():
    item = {"component": "NE555", "expected_keywords": ["18"], "page": None}
    docs = [_doc("16 V"), _doc("18 V"), _doc("18 V again")]
    assert first_hit_rank(docs, item) == 2
    assert first_hit_rank(docs[:1], item) is None


def test_question_set_is_well_formed():
    ids = [q["id"] for q in QUESTIONS]
    assert len(ids) == len(set(ids)), "duplicate ids"
    test_split = [q for q in QUESTIONS if q["split"] == "test"]
    assert len(test_split) >= 30, "the homework requires at least 30 test items"

    components = {p.stem.upper() for p in config.DATA_DIR.glob("*.pdf")}
    for q in QUESTIONS:
        assert q["split"] in {"dev", "test"}
        assert q["type"] in {"table", "text", "unanswerable"}
        assert q["question"].strip() and q["answer"].strip()
        if q["type"] == "unanswerable":
            assert q["expected_keywords"] == []
        else:
            assert q["component"] in components, q["id"]
            assert q["expected_keywords"], q["id"]


def test_answer_part_drops_the_justification():
    answer = "26 V [1]\n\nJustification: the datasheet states that VS can be 5 V..."
    assert answer_part(answer) == "26 V [1]"
    assert answer_part("  18 V [5]  ") == "18 V [5]"


class _Reply:
    def __init__(self, content):
        self.content = content


def _fake_judge(monkeypatch, reply):
    """Replace the judge LLM by a canned reply and return the prompts it saw."""
    seen = []
    monkeypatch.setattr(evaluate, "get_llm", lambda model=None: None)
    monkeypatch.setattr(evaluate, "invoke_llm",
                        lambda llm, prompt, model: seen.append(prompt) or _Reply(reply))
    return seen


def test_judge_reads_the_last_verdict_and_never_sees_the_justification(monkeypatch):
    seen = _fake_judge(monkeypatch, "Reference value: 6 V\nCandidate value: 26 V\nVERDICT: INCORRECT")
    correct, reply = evaluate.judge("Max VS?", "6 V.", "26 V [1]\n\nJustification: trust me")
    assert correct is False and "26 V" in reply
    assert "trust me" not in seen[0]

    _fake_judge(monkeypatch, "Reference value: 18 V\nCandidate value: 18 V\nVERDICT: **CORRECT**")
    assert evaluate.judge("Max VCC?", "18 V.", "18 V [5]")[0] is True


def test_judge_without_verdict_counts_as_incorrect(monkeypatch):
    _fake_judge(monkeypatch, "I am not sure.")
    assert evaluate.judge("Q?", "1 V", "1 V")[0] is False


def test_not_found_answers_are_graded_by_rule(monkeypatch):
    seen = _fake_judge(monkeypatch, "VERDICT: CORRECT")  # the LLM must not be asked
    assert evaluate.judge("Max VI?", "35 V.", "Not found in the datasheets.")[0] is False
    assert evaluate.judge("I2C address?", "Not found: no I2C.", "Not found in the datasheets.")[0] is True
    assert evaluate.judge("I2C address?", "Not found: no I2C.", "0x48 [1]")[0] is False
    assert seen == []
