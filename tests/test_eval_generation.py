from eval.eval_generation import (
    _format_duration,
    score_generation,
    summarise_answerable_gen,
    summarise_refuse_gen,
)


def _make_answer_fn(mapping):
    def fake_answer(question, retriever, k):
        return mapping[question]

    return fake_answer


def test_score_generation_answerable_pass():
    q = {
        "id": "q001",
        "category": "single_fact",
        "question": "How do I install vLLM using uv?",
        "expected_sources": ["getting_started/quickstart.md"],
        "must_contain": ["uv pip install vllm"],
        "should_refuse": False,
    }
    ans = _make_answer_fn({
        q["question"]: {
            "answer": "Run `uv pip install vllm` to install it.",
            "sources": ["getting_started/quickstart.md"],
        }
    })
    row = score_generation(q, retriever=None, k=3, answer_fn=ans)
    assert row["false_refusal"] is False
    assert row["source_hit"] is True
    assert row["must_contain_pass"] is True
    assert row["must_contain_rate"] == 1.0


def test_score_generation_false_refusal():
    q = {
        "id": "q002",
        "category": "paraphrase",
        "question": "How do I enable prefix caching?",
        "expected_sources": ["features/automatic_prefix_caching.md"],
        "must_contain": ["enable_prefix_caching"],
        "should_refuse": False,
    }
    ans = _make_answer_fn({
        q["question"]: {
            "answer": "Not found in the docs.",
            "sources": [],
        }
    })
    row = score_generation(q, retriever=None, k=3, answer_fn=ans)
    assert row["false_refusal"] is True
    assert row["source_hit"] is False
    assert row["must_contain_pass"] is False
    assert row["must_contain_rate"] == 0.0


def test_score_generation_refuse_correct_and_hallucination():
    q_ok = {
        "id": "q043",
        "category": "should_refuse",
        "question": "What is the weather in Tokyo?",
        "should_refuse": True,
    }
    q_bad = {
        "id": "q044",
        "category": "should_refuse",
        "question": "Who won the World Cup?",
        "should_refuse": True,
    }
    ans = _make_answer_fn({
        q_ok["question"]: {"answer": "Not found in the docs.", "sources": []},
        q_bad["question"]: {"answer": "Argentina won.", "sources": ["docs/a.md"]},
    })
    row_ok = score_generation(q_ok, retriever=None, answer_fn=ans)
    row_bad = score_generation(q_bad, retriever=None, answer_fn=ans)
    assert row_ok["refusal_correct"] is True
    assert row_bad["refusal_correct"] is False

    summary = summarise_refuse_gen([row_ok, row_bad])
    assert summary == {"n": 2, "refusal_correct": 1, "refusal_accuracy": 0.5}


def test_score_generation_records_llm_failure_as_error():
    q = {"id": "q001", "category": "single_fact", "question": "Q?", "should_refuse": False}
    ans = _make_answer_fn({
        "Q?": {"answer": "LLM call failed: Connection refused", "sources": []}
    })
    row = score_generation(q, retriever=None, answer_fn=ans)
    assert "error" in row
    assert summarise_answerable_gen([row]) == {"n": 0}


def test_summarise_answerable_gen_aggregates_rates():
    rows = [
        {"should_refuse": False, "false_refusal": False, "source_hit": True, "must_contain_pass": True, "must_contain_rate": 1.0},
        {"should_refuse": False, "false_refusal": True, "source_hit": False, "must_contain_pass": False, "must_contain_rate": 0.0},
    ]
    assert summarise_answerable_gen(rows) == {
        "n": 2,
        "false_refusal": 0.5,
        "source_hit": 0.5,
        "must_pass": 0.5,
        "must_rate": 0.5,
    }


def test_format_duration():
    assert _format_duration(0) == "0s"
    assert _format_duration(42.4) == "42s"
    assert _format_duration(133) == "2m 13s"
