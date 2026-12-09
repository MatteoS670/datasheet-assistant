"""Smoke tests of the RAG layer that need neither Ollama nor the vector index."""
import httpx
import pytest
from langchain_core.documents import Document

import config
from src.rag import (LLMUnavailableError, answer_question, check_ollama, detect_components, format_docs,
                     invoke_llm)


@pytest.mark.parametrize("question, expected", [
    ("What is the I2C address of the TMP102?", ["TMP102"]),
    ("max input voltage of a 7805?", ["UA78"]),            # alias
    ("Compare LM358 and lm317", ["LM317", "LM358"]),        # several, case-insensitive
    ("propagation delay of the 74LS00", ["SN74LS00"]),      # alias
    ("What is VDD?", []),                                   # no component named
    ("Is the LM3170 supported?", []),                       # no partial match
])
def test_detect_components(question, expected):
    assert detect_components(question) == expected


def test_format_docs_numbers_sources_for_citations():
    docs = [
        Document(page_content="a", metadata={"source": "x.pdf", "page": 3, "chunk_type": "table",
                                             "section": "Absolute Maximum Ratings"}),
        Document(page_content="b", metadata={"source": "y.pdf", "page": 1, "chunk_type": "text", "section": ""}),
    ]
    text = format_docs(docs)
    assert text.startswith("[1] x.pdf, page 3 (table, section: Absolute Maximum Ratings)\na")
    assert "[2] y.pdf, page 1 (text)\nb" in text


@pytest.mark.parametrize("question", ["", "   ", None])
def test_empty_question_is_rejected(question):
    with pytest.raises(ValueError):
        answer_question(question)


@pytest.mark.parametrize("error", [
    ConnectionError("Failed to connect to Ollama"),          # plain requests
    httpx.ConnectError("connection refused"),               # streaming requests (ChatOllama)
])
def test_ollama_connection_error_becomes_clear_error(error):
    class Unreachable:
        def invoke(self, _inputs):
            raise error

    with pytest.raises(LLMUnavailableError, match="Cannot reach Ollama"):
        invoke_llm(Unreachable(), {})


def test_check_ollama_when_server_is_down(monkeypatch):
    monkeypatch.setattr(config, "OLLAMA_BASE_URL", "http://127.0.0.1:9")  # nothing listens there
    with pytest.raises(LLMUnavailableError, match="Cannot reach Ollama"):
        check_ollama("llama3.1:8b-instruct-q4_0")


def test_check_ollama_reports_missing_model(monkeypatch):
    from ollama import Client, ListResponse

    installed = ListResponse(models=[ListResponse.Model(model="llama3.2:3b")])
    monkeypatch.setattr(Client, "list", lambda self: installed)
    check_ollama("llama3.2:3b")                       # installed: no error
    with pytest.raises(LLMUnavailableError, match="ollama pull mistral:7b"):
        check_ollama("llama3.2:3b", "mistral:7b")
