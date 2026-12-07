import hashlib
import json
import os

import numpy as np
from rank_bm25 import BM25Okapi


# Words that are too common to carry signal. Removed from both chunks and
# queries so matching "how" and "do" stops inflating every chunk's score.
STOPWORDS = {
    "a", "an", "the",
    "is", "are", "was", "were", "be", "been", "being",
    "do", "does", "did", "have", "has", "had",
    "i", "you", "we", "they", "he", "she", "it",
    "my", "your", "our", "their", "its",
    "how", "what", "why", "when", "where", "which", "who",
    "this", "that", "these", "those",
    "of", "to", "in", "on", "for", "with", "by", "at", "from", "as",
    "or", "and", "but", "if", "so", "not",
    "can", "could", "would", "should", "will", "may", "might",
    "work", "works", "need", "needs", "want", "wants",
}


def tokenize(text):
    text = text.lower()
    words = []
    current = ""
    for ch in text:
        if ch.isalnum():
            current = current + ch
        else:
            if current != "":
                words.append(current)
                current = ""
    if current != "":
        words.append(current)

    # drop stopwords
    meaningful = []
    for w in words:
        if w not in STOPWORDS:
            meaningful.append(w)
    return meaningful


# BM25 results scoring below this are dropped before fusion.
MIN_SCORE = 1.0

# Semantic results with cosine similarity at or below this are dropped before
# fusion. 0.0 only removes unrelated/opposite chunks. Tune it against
# `python eval/runeval.py` before raising it.
MIN_SIMILARITY = 0.0

# Reciprocal Rank Fusion constant: larger values flatten the gap between ranks.
RRF_K = 60

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
RERANK_CANDIDATES = 10
RERANK_WEIGHT = 0.75


class SentenceTransformerEmbedder:
    """Default embedder. Imported lazily so that code which injects its own
    embedder (tests, benchmarks) does not need torch installed."""

    name = EMBEDDING_MODEL

    def __init__(self, model_name=EMBEDDING_MODEL, query_prefix=None):
        from sentence_transformers import SentenceTransformer

        print(f"Loading {model_name}...")
        self.name = model_name
        if query_prefix is None:
            query_prefix = BGE_QUERY_PREFIX if "bge-" in model_name.lower() else ""
        self.query_prefix = query_prefix
        self._model = SentenceTransformer(model_name)

    def encode(self, texts):
        return self._model.encode(
            texts, batch_size=32, show_progress_bar=len(texts) > 64
        )

    def encode_query(self, query):
        return self.encode([self.query_prefix + query])


class CrossEncoderReranker:
    """Default reranker. Imported lazily so tests without torch still run."""

    def __init__(self, model_name=RERANKER_MODEL):
        from sentence_transformers import CrossEncoder

        print(f"Loading reranker {model_name}...")
        self.name = model_name
        self._model = CrossEncoder(model_name)

    def predict(self, pairs):
        return self._model.predict(pairs)


def _normalize(vectors):
    """L2-normalise rows so cosine similarity becomes a plain dot product."""
    vectors = np.asarray(vectors, dtype=np.float32)
    if vectors.ndim == 1:
        vectors = vectors[None, :]
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return vectors / norms


class Retriever:
    """Hybrid retriever: BM25 keyword ranking fused with embedding similarity
    using Reciprocal Rank Fusion.

    embedder: any object with `encode(list_of_str) -> 2D array`. Defaults to
        sentence-transformers BAAI/bge-small-en-v1.5, loaded on first use.
        May also provide `encode_query(str)` for model-specific query prefixes.
    reranker: any object with `predict(pairs) -> scores`. Defaults to
        cross-encoder/ms-marco-MiniLM-L-6-v2 when using the default embedder.
        Pass `False` to disable reranking, or an instance to inject your own.
    cache_path: where chunk embeddings are cached. Defaults to
        `embeddings.npz` next to the chunks file. The cache stores a
        fingerprint of the model name and chunk text, so it is rebuilt
        automatically whenever the chunks or the model change.
    """

    def __init__(self, chunks_path="data/chunks.json", embedder=None, cache_path=None, reranker=None):
        with open(chunks_path, encoding="utf-8") as f:
            self.chunks = json.load(f)

        # 1. BM25
        word_lists = [tokenize(chunk["text"]) for chunk in self.chunks]
        self.bm25 = BM25Okapi(word_lists)

        # 2. Embeddings
        self.embedder = embedder if embedder is not None else SentenceTransformerEmbedder()
        if cache_path is None:
            cache_path = os.path.join(os.path.dirname(os.path.abspath(chunks_path)), "embeddings.npz")
        self.cache_path = cache_path
        self.embeddings = self._load_or_build_embeddings()

        # 3. Reranker (auto-loaded only when using the default embedder, or when
        #    explicitly passed; pass reranker=False to disable)
        if reranker is False:
            self.reranker = None
        elif reranker is not None:
            self.reranker = reranker
        elif embedder is None:
            self.reranker = CrossEncoderReranker()
        else:
            self.reranker = None

    # ------------------------------------------------------------------ cache

    def _fingerprint(self):
        h = hashlib.sha256()
        h.update(str(getattr(self.embedder, "name", type(self.embedder).__name__)).encode("utf-8"))
        for chunk in self.chunks:
            h.update(b"\x00")
            h.update(chunk["text"].encode("utf-8"))
        return h.hexdigest()

    def _load_or_build_embeddings(self):
        fingerprint = self._fingerprint()

        if os.path.exists(self.cache_path):
            try:
                with np.load(self.cache_path, allow_pickle=False) as cached:
                    if str(cached["fingerprint"]) == fingerprint:
                        embeddings = cached["embeddings"]
                        if embeddings.shape[0] == len(self.chunks):
                            # FIXED: Removed the absolute file path
                            print("Loaded cached embeddings from data/embeddings.npz")
                            return embeddings
            except (OSError, ValueError, KeyError):
                pass  # unreadable or old-format cache: rebuild below
            print("Embedding cache is out of date; rebuilding...")

        print(f"Encoding {len(self.chunks)} chunks...")
        embeddings = _normalize(self.embedder.encode([c["text"] for c in self.chunks]))

        try:
            np.savez(self.cache_path, embeddings=embeddings, fingerprint=np.array(fingerprint))
            print(f"Saved embeddings to {os.path.basename(self.cache_path)}")
        except OSError as e:
            print(f"Could not save embedding cache ({e}); continuing without it.")
        return embeddings

    # ---------------------------------------------------------------- ranking

    def semantic_scores(self, query):
        """Cosine similarity of the query to every chunk, in chunk order."""
        if hasattr(self.embedder, "encode_query"):
            raw = self.embedder.encode_query(query)
        else:
            raw = self.embedder.encode([query])
        query_vector = _normalize(raw)[0]
        return self.embeddings @ query_vector

    def raw_scores(self, query):
        """BM25 only: return [(index, score), ...] for every chunk, unfiltered
        by MIN_SCORE, best first. Used by eval/runeval.py to observe the raw
        keyword score distribution when tuning MIN_SCORE."""
        query_words = tokenize(query)
        if not query_words:
            return []

        scores = self.bm25.get_scores(query_words)
        return sorted(
            ((i, float(s)) for i, s in enumerate(scores)),
            key=lambda x: x[1],
            reverse=True,
        )

    def search(self, query, k=3):
        query_words = tokenize(query)
        if not query_words or k <= 0:
            return []

        # 1. BM25 ranking, with weak matches removed before fusion.
        bm25_ranked = [
            i for i, score in self.raw_scores(query) if score >= MIN_SCORE
        ]

        # 2. Semantic ranking, same idea.
        similarities = self.semantic_scores(query)
        semantic_ranked = [
            int(i) for i in np.argsort(-similarities) if similarities[i] > MIN_SIMILARITY
        ]

        # 3. Reciprocal Rank Fusion: each list contributes 1 / (RRF_K + rank),
        #    rank starting at 1. Chunks that both lists like rise to the top.
        rrf_scores = {}
        for ranked in (bm25_ranked, semantic_ranked):
            for rank, i in enumerate(ranked, start=1):
                rrf_scores[i] = rrf_scores.get(i, 0.0) + 1.0 / (RRF_K + rank)

        merged = sorted(rrf_scores.items(), key=lambda x: (-x[1], x[0]))

        # 4. Optional cross-encoder reranking blended with RRF over top candidates.
        if self.reranker is not None and merged:
            candidates = merged[: max(k, RERANK_CANDIDATES)]
            pairs = [(query, self.chunks[i]["text"]) for i, _ in candidates]
            rerank_scores = [float(s) for s in self.reranker.predict(pairs)]
            rrf_vals = [s for _, s in candidates]
            r_min, r_max = min(rrf_vals), max(rrf_vals)
            c_min, c_max = min(rerank_scores), max(rerank_scores)
            blended = []
            for (i, rrf_score), ce_score in zip(candidates, rerank_scores):
                r_norm = (rrf_score - r_min) / (r_max - r_min) if r_max > r_min else 1.0
                c_norm = (ce_score - c_min) / (c_max - c_min) if c_max > c_min else 1.0
                blended.append((i, RERANK_WEIGHT * c_norm + (1.0 - RERANK_WEIGHT) * r_norm))
            merged = sorted(blended, key=lambda item: (-item[1], item[0]))

        # 5. Prefer one chunk per source; fill any remaining slots afterwards.
        results = []
        seen_sources = set()
        deferred = []

        for i, score in merged:
            chunk = self.chunks[i]
            if chunk["source"] in seen_sources:
                deferred.append((i, score))
                continue
            seen_sources.add(chunk["source"])
            results.append(self._result(chunk, score))
            if len(results) >= k:
                return results

        for i, score in deferred:
            results.append(self._result(self.chunks[i], score))
            if len(results) >= k:
                break

        return results

    @staticmethod
    def _result(chunk, score):
        return {
            "text": chunk["text"],
            "source": chunk["source"],
            "heading": chunk.get("heading", ""),
            # Blended CE/RRF score in [0, 1] when reranking is enabled;
            # raw RRF score (about 0.016 to 0.033) when it is disabled.
            "score": score,
        }
