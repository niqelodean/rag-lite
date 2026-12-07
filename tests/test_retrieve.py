import json
import zlib

import numpy as np
import pytest

import retrieve
from retrieve import RRF_K, Retriever, tokenize


# --- test embedder ----------------------------------------------------------

class BagOfWordsEmbedder:
    """Tiny deterministic stand-in for the real model: one dimension per word.

    `synonyms` maps a word to another word, so a query can be "semantically"
    close to a chunk it shares no keywords with. Counts how often it is asked
    to encode, so tests can check the embedding cache.
    """

    def __init__(self, name="bag-of-words", synonyms=None, dim=512):
        self.name = name
        self.synonyms = synonyms or {}
        self.dim = dim
        self.calls = 0

    def encode(self, texts):
        self.calls += 1
        vectors = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in tokenize(text):
                word = self.synonyms.get(word, word)
                vectors[row, zlib.crc32(word.encode("utf-8")) % self.dim] += 1.0
        return vectors


# --- tokenize --------------------------------------------------------------

def test_tokenize_lowercases_and_splits_on_punctuation():
    assert tokenize("Path-Parameters, Query!") == ["path", "parameters", "query"]


def test_tokenize_drops_stopwords():
    assert tokenize("How do I use the Depends") == ["use", "depends"]


def test_tokenize_treats_work_as_a_stopword():
    # "work"/"need"/"want" are deliberately filtered: they match too many chunks.
    assert tokenize("how do path parameters work") == ["path", "parameters"]


@pytest.mark.parametrize("text", ["", "   ", "how do I", "?!..."])
def test_tokenize_returns_empty_list_when_nothing_meaningful(text):
    assert tokenize(text) == []


# --- Retriever -------------------------------------------------------------

CHUNKS = [
    ("tutorial/path-params.md", "Path Parameters",
     "Path parameters let you declare variables in the URL path of an endpoint"),
    ("tutorial/query-params.md", "Query Parameters",
     "Query parameters are key value pairs after the question mark in a URL"),
    ("tutorial/dependencies.md", "Dependencies",
     "Dependency injection with Depends lets you share logic between endpoints"),
    ("advanced/response-headers.md", "Response Headers",
     "Response headers can be set using the Response object in an endpoint"),
    ("tutorial/cors.md", "CORS",
     "CORS middleware allows browsers to call your API from other origins"),
    ("tutorial/background-tasks.md", "Background Tasks",
     "Background tasks run after returning a response to the client"),
    ("tutorial/security.md", "Security",
     "OAuth2 with password flow and bearer tokens secures your endpoints"),
    ("tutorial/testing.md", "Testing",
     "Testing uses TestClient to send requests to your application"),
]


def write_chunks(path, chunks=CHUNKS):
    path.write_text(
        json.dumps([
            {"source": source, "heading": heading, "text": text}
            for source, heading, text in chunks
        ]),
        encoding="utf-8",
    )


@pytest.fixture
def chunks_path(tmp_path):
    path = tmp_path / "chunks.json"
    write_chunks(path)
    return path


@pytest.fixture
def retriever(chunks_path):
    return Retriever(str(chunks_path), embedder=BagOfWordsEmbedder())


def test_most_relevant_chunk_is_ranked_first(retriever):
    results = retriever.search("path parameters")
    assert results[0]["source"] == "tutorial/path-params.md"


def test_result_has_expected_fields(retriever):
    result = retriever.search("cors")[0]
    assert set(result) == {"text", "source", "heading", "score"}
    assert result["heading"] == "CORS"
    assert result["score"] > 0


def test_results_are_sorted_by_score_descending(retriever):
    results = retriever.search("cors background testing", k=5)
    scores = [r["score"] for r in results]
    assert len(scores) == 3
    assert scores == sorted(scores, reverse=True)


def test_k_limits_number_of_results(retriever):
    assert len(retriever.search("cors background testing", k=2)) == 2
    assert len(retriever.search("cors background testing", k=10)) == 3


@pytest.mark.parametrize("query", ["", "how do I", "?!"])
def test_empty_or_stopword_only_query_returns_nothing(retriever, query):
    assert retriever.search(query) == []


@pytest.mark.parametrize("k", [0, -1])
def test_non_positive_k_returns_nothing(retriever, k):
    assert retriever.search("path parameters", k=k) == []


def test_query_unrelated_to_every_chunk_returns_nothing(retriever):
    # No keyword overlap and no semantic similarity: both rankers drop it.
    assert retriever.search("kubernetes") == []


def test_min_score_and_min_similarity_filter_weak_matches(retriever, monkeypatch):
    assert retriever.search("path parameters")  # sanity: matches by default
    monkeypatch.setattr(retrieve, "MIN_SCORE", 1000.0)
    monkeypatch.setattr(retrieve, "MIN_SIMILARITY", 1.1)
    assert retriever.search("path parameters") == []


def test_min_score_only_removes_the_keyword_side(retriever, monkeypatch):
    monkeypatch.setattr(retrieve, "MIN_SCORE", 1000.0)
    # Semantic similarity still finds the chunk even though BM25 is filtered out.
    assert retriever.search("path parameters")[0]["source"] == "tutorial/path-params.md"


def test_missing_heading_defaults_to_empty_string(tmp_path):
    path = tmp_path / "chunks.json"
    chunks = [
        {"source": f"doc{i}.md", "text": text}
        for i, (_, _, text) in enumerate(CHUNKS)
    ]
    path.write_text(json.dumps(chunks), encoding="utf-8")

    result = Retriever(str(path), embedder=BagOfWordsEmbedder()).search("cors")[0]

    assert result["heading"] == ""


# --- hybrid behaviour -------------------------------------------------------

def test_semantic_match_finds_chunk_with_no_shared_keywords(chunks_path):
    # "header" never appears in the chunk ("headers" does), so BM25 alone fails.
    query = "add a custom header"
    plain = Retriever(str(chunks_path), embedder=BagOfWordsEmbedder())
    assert plain.raw_scores(query)[0][1] == 0.0
    assert plain.search(query) == []

    semantic = Retriever(
        str(chunks_path),
        embedder=BagOfWordsEmbedder(name="synonyms", synonyms={"header": "headers"}),
    )
    assert semantic.search(query)[0]["source"] == "advanced/response-headers.md"


def test_chunk_ranked_by_both_rankers_gets_both_rrf_contributions(retriever):
    # Only the CORS chunk matches "cors" by keyword AND by similarity, both at rank 1.
    result = retriever.search("cors")[0]
    assert result["score"] == pytest.approx(2.0 / (RRF_K + 1))


def test_chunk_ranked_by_one_ranker_gets_one_contribution(chunks_path, monkeypatch):
    monkeypatch.setattr(retrieve, "MIN_SCORE", 1000.0)  # keyword side off
    result = Retriever(str(chunks_path), embedder=BagOfWordsEmbedder()).search("cors")[0]
    assert result["score"] == pytest.approx(1.0 / (RRF_K + 1))


def test_one_chunk_per_source_is_preferred(tmp_path):
    path = tmp_path / "chunks.json"
    write_chunks(path, [
        ("a.md", "A1", "cors middleware origins"),
        ("a.md", "A2", "cors middleware credentials"),
        ("b.md", "B1", "cors browsers"),
    ])
    results = Retriever(str(path), embedder=BagOfWordsEmbedder()).search("cors middleware", k=2)
    assert [r["source"] for r in results] == ["a.md", "b.md"]


# --- embedding cache --------------------------------------------------------

def test_cache_is_written_next_to_the_chunks_file(tmp_path, chunks_path):
    Retriever(str(chunks_path), embedder=BagOfWordsEmbedder())
    assert (tmp_path / "embeddings.npz").exists()


def test_cache_is_reused_when_nothing_changed(chunks_path):
    first = BagOfWordsEmbedder()
    Retriever(str(chunks_path), embedder=first)
    assert first.calls == 1  # encoded all chunks once

    second = BagOfWordsEmbedder()
    Retriever(str(chunks_path), embedder=second)
    assert second.calls == 0  # loaded from cache, nothing encoded


def test_cache_is_rebuilt_when_chunk_text_changes(tmp_path, chunks_path):
    Retriever(str(chunks_path), embedder=BagOfWordsEmbedder())

    edited = list(CHUNKS)
    edited[0] = (edited[0][0], edited[0][1], "Completely different text about kubernetes")
    write_chunks(chunks_path, edited)

    embedder = BagOfWordsEmbedder()
    rebuilt = Retriever(str(chunks_path), embedder=embedder)

    assert embedder.calls == 1
    assert rebuilt.search("kubernetes")[0]["source"] == "tutorial/path-params.md"


def test_cache_with_wrong_number_of_chunks_never_causes_index_errors(chunks_path):
    Retriever(str(chunks_path), embedder=BagOfWordsEmbedder())  # caches 8 chunks

    write_chunks(chunks_path, CHUNKS[:3])  # re-chunked: only 3 now
    rebuilt = Retriever(str(chunks_path), embedder=BagOfWordsEmbedder())

    assert rebuilt.embeddings.shape[0] == 3
    assert rebuilt.search("path parameters")[0]["source"] == "tutorial/path-params.md"


def test_cache_is_rebuilt_when_the_model_changes(chunks_path):
    Retriever(str(chunks_path), embedder=BagOfWordsEmbedder(name="model-a"))

    other = BagOfWordsEmbedder(name="model-b")
    Retriever(str(chunks_path), embedder=other)

    assert other.calls == 1


def test_corrupt_cache_file_is_ignored_and_rebuilt(tmp_path, chunks_path):
    (tmp_path / "embeddings.npz").write_bytes(b"this is not a numpy file")

    embedder = BagOfWordsEmbedder()
    retriever = Retriever(str(chunks_path), embedder=embedder)

    assert embedder.calls == 1
    assert retriever.search("cors")[0]["source"] == "tutorial/cors.md"


def test_custom_cache_path_is_respected(tmp_path, chunks_path):
    custom = tmp_path / "elsewhere.npz"
    Retriever(str(chunks_path), embedder=BagOfWordsEmbedder(), cache_path=str(custom))
    assert custom.exists()
    assert not (tmp_path / "embeddings.npz").exists()


def test_raw_scores_are_bm25_only_and_sorted(retriever):
    ranked = retriever.raw_scores("path parameters")
    scores = [s for _, s in ranked]
    assert scores == sorted(scores, reverse=True)
    assert retriever.chunks[ranked[0][0]]["source"] == "tutorial/path-params.md"
    assert retriever.raw_scores("how do I") == []


def test_semantic_scores_uses_encode_query_when_available(chunks_path):
    class QueryPrefixEmbedder(BagOfWordsEmbedder):
        def __init__(self):
            super().__init__(name="query-prefix")
            self.queries = []

        def encode_query(self, query):
            self.queries.append(query)
            return self.encode(["prefix " + query])

    embedder = QueryPrefixEmbedder()
    r = Retriever(str(chunks_path), embedder=embedder)
    r.semantic_scores("cors")
    assert embedder.queries == ["cors"]


def test_reranker_reorders_candidates(chunks_path):
    class FakeReranker:
        def predict(self, pairs):
            # Prefer whichever chunk mentions "TestClient"
            return [10.0 if "TestClient" in text else 1.0 for _, text in pairs]

    r = Retriever(str(chunks_path), embedder=BagOfWordsEmbedder(), reranker=FakeReranker())
    results = r.search("cors testing", k=3)
    assert results[0]["source"] == "tutorial/testing.md"
    assert 0.0 < results[0]["score"] <= 1.0


def test_reranker_blends_with_rrf_on_tie(chunks_path):
    class TieReranker:
        def predict(self, pairs):
            return [0.5 for _ in pairs]

    r = Retriever(str(chunks_path), embedder=BagOfWordsEmbedder(), reranker=TieReranker())
    baseline = Retriever(str(chunks_path), embedder=BagOfWordsEmbedder(), reranker=False)
    assert [x["source"] for x in r.search("path parameters", k=3)] == [
        x["source"] for x in baseline.search("path parameters", k=3)
    ]


def test_reranker_false_disables_reranking(chunks_path):
    r = Retriever(str(chunks_path), embedder=BagOfWordsEmbedder(), reranker=False)
    assert r.reranker is None
    assert r.search("cors")[0]["source"] == "tutorial/cors.md"
