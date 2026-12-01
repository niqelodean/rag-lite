import pytest
from ask import answer, stream_answer, build_context

class MockRetriever:
    def __init__(self, chunks):
        self._chunks = chunks
    def search(self, q, k):
        return self._chunks

def test_refusal_empty_retrieval():
    retriever = MockRetriever([])
    res = answer("How do I do X?", retriever)
    assert res["answer"] == "Not found in the docs."
    assert res["sources"] == []

def test_stream_refusal_empty_retrieval():
    retriever = MockRetriever([])
    res = list(stream_answer("How do I do X?", retriever))
    assert len(res) == 1
    assert "Not found in the docs." in res[0]

# Note: In a real test, you would mock call_llm and stream_llm 
# to avoid hitting Ollama during CI. 