import json

import pytest

import ask
from ask import REFUSAL, answer, is_refusal, stream_answer


class MockRetriever:
    def __init__(self, chunks):
        self._chunks = chunks

    def search(self, q, k):
        return self._chunks


CHUNKS = [
    {"source": "features/lora.md", "text": "Use --enable-lora."},
    {"source": "features/lora.md", "text": "More about LoRA."},
    {"source": "usage/faq.md", "text": "FAQ text."},
]


def events(question="q", chunks=CHUNKS):
    return [json.loads(line) for line in stream_answer(question, MockRetriever(chunks))]


def fake_tokens(monkeypatch, tokens):
    monkeypatch.setattr(ask, "stream_llm", lambda prompt: iter(tokens))


# --- is_refusal ------------------------------------------------------------

@pytest.mark.parametrize("text", [
    "Not found in the docs.",
    '"Not found in the docs."',
    "  not found in the docs  ",
    "**Not found in the docs.**",
    "Not found in the docs. However, vLLM ...",
])
def test_is_refusal_true(text):
    assert is_refusal(text)


@pytest.mark.parametrize("text", [
    "",
    "Use --enable-lora to enable it.",
    "Not",
    "The answer is: Not found in the docs.",
])
def test_is_refusal_false(text):
    assert not is_refusal(text)


# --- non-streaming ---------------------------------------------------------

def test_refusal_empty_retrieval():
    res = answer("How do I do X?", MockRetriever([]))
    assert res == {"answer": REFUSAL, "sources": []}


def test_answer_returns_deduplicated_sources(monkeypatch):
    monkeypatch.setattr(ask, "call_llm", lambda prompt: "Use --enable-lora.")
    res = answer("How do I enable LoRA?", MockRetriever(CHUNKS))
    assert res["answer"] == "Use --enable-lora."
    assert res["sources"] == ["features/lora.md", "usage/faq.md"]


def test_answer_refusal_from_model_has_no_sources(monkeypatch):
    monkeypatch.setattr(ask, "call_llm", lambda prompt: '"Not found in the docs."')
    res = answer("Terraform?", MockRetriever(CHUNKS))
    assert res == {"answer": REFUSAL, "sources": []}


def test_answer_reports_llm_failure_without_sources(monkeypatch):
    def boom(prompt):
        raise RuntimeError("ollama down")

    monkeypatch.setattr(ask, "call_llm", boom)
    res = answer("q", MockRetriever(CHUNKS))
    assert "LLM call failed" in res["answer"] and res["sources"] == []


def test_both_paths_use_the_same_prompt(monkeypatch):
    seen = []
    monkeypatch.setattr(ask, "call_llm", lambda p: seen.append(p) or "ok")
    monkeypatch.setattr(ask, "stream_llm", lambda p: seen.append(p) or iter(["ok ok ok ok ok ok ok ok ok"]))
    answer("q", MockRetriever(CHUNKS))
    list(stream_answer("q", MockRetriever(CHUNKS)))
    assert seen[0] == seen[1] and ask.SYSTEM_PROMPT in seen[0]


# --- streaming -------------------------------------------------------------

def test_stream_empty_retrieval_refuses_without_sources():
    ev = events(chunks=[])
    assert ev == [{"type": "answer", "text": REFUSAL}]


def test_stream_refusal_split_across_tokens_sends_no_sources(monkeypatch):
    fake_tokens(monkeypatch, ["Not", " found", " in", " the", " docs", "."])
    ev = events()
    assert ev == [{"type": "answer", "text": REFUSAL}]


def test_stream_refusal_in_one_token_sends_no_sources(monkeypatch):
    fake_tokens(monkeypatch, [REFUSAL])
    assert events() == [{"type": "answer", "text": REFUSAL}]


def test_stream_real_answer_sends_sources_first_then_all_tokens(monkeypatch):
    tokens = ["Use", " --enable-lora", " when", " you", " start", " the", " server", "."]
    fake_tokens(monkeypatch, tokens)
    ev = events()
    assert ev[0] == {"type": "sources", "sources": ["features/lora.md", "usage/faq.md"]}
    assert "".join(e["text"] for e in ev[1:]) == "".join(tokens)


def test_stream_short_real_answer_is_not_lost(monkeypatch):
    fake_tokens(monkeypatch, ["Yes", "."])
    ev = events()
    assert ev[0]["type"] == "sources"
    assert "".join(e["text"] for e in ev[1:]) == "Yes."


def test_stream_with_no_tokens_still_returns_sources(monkeypatch):
    fake_tokens(monkeypatch, [])
    assert events()[0]["type"] == "sources"
