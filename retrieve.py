import os
import torch
import json
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, util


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

MIN_SCORE = 1.0

class Retriever:
    def __init__(self, chunks_path="data/chunks.json"):
        with open(chunks_path) as f:
            self.chunks = json.load(f)

        # 1. Setup BM25
        word_lists = []
        for chunk in self.chunks:
            word_lists.append(tokenize(chunk["text"]))
        self.bm25 = BM25Okapi(word_lists)

        # 2. Setup Embeddings (Fast model)
        print("Loading all-MiniLM-L6-v2...")
        self.model = SentenceTransformer("all-MiniLM-L6-v2")
        
        # 3. Cache Embeddings
        emb_cache_path = "data/embeddings.pt"
        if os.path.exists(emb_cache_path):
            print(f"Loading cached embeddings from {emb_cache_path}...")
            self.embeddings = torch.load(emb_cache_path, map_location="cpu")
        else:
            print(f"Encoding {len(self.chunks)} chunks...")
            chunk_texts = [c['text'] for c in self.chunks]
            
            self.embeddings = self.model.encode(
                chunk_texts, 
                convert_to_tensor=True, 
                show_progress_bar=True, 
                batch_size=32
            )
            
            print(f"Saving embeddings to {emb_cache_path}...")
            torch.save(self.embeddings, emb_cache_path)

    def search(self, query, k=3):
        query_words = tokenize(query)
        if not query_words or k <= 0:
            return []

        # --- 1. BM25 Ranking ---
        scores = self.bm25.get_scores(query_words)
        bm25_ranked = sorted(
            ((float(score), i) for i, score in enumerate(scores)),
            reverse=True,
        )
        
        # Filter out BM25 garbage before it enters the fusion
        bm25_ranked = [x for x in bm25_ranked if x[0] >= MIN_SCORE]

        # --- 2. Semantic Ranking ---
        query_embedding = self.model.encode(query, convert_to_tensor=True)
        semantic_scores = util.cos_sim(query_embedding, self.embeddings)[0]
        
        semantic_ranked = sorted(
            ((float(score), i) for i, score in enumerate(semantic_scores)),
            reverse=True,
        )

        # --- 3. Reciprocal Rank Fusion (RRF) ---
        # RRF_K is a constant (usually 60) that dampens the impact of high ranks
        RRF_K = 60
        rrf_scores = {}
        
        # Add BM25 ranks
        for rank, (score, i) in enumerate(bm25_ranked):
            rrf_scores[i] = rrf_scores.get(i, 0.0) + (1.0 / (rank + RRF_K))
            
        # Add Semantic ranks
        for rank, (score, i) in enumerate(semantic_ranked):
            rrf_scores[i] = rrf_scores.get(i, 0.0) + (1.0 / (rank + RRF_K))

        # Sort merged indices by the new RRF score
        merged_ranked = sorted(
            ((score, i) for i, score in rrf_scores.items()),
            reverse=True,
        )

        # --- 4. Deduplicate by Source ---
        results = []
        seen_sources = set()
        deferred = []

        # Loop over the FUSED rankings, not just BM25
        for rrf_score, i in merged_ranked:
            chunk = self.chunks[i]
            source = chunk["source"]

            if source in seen_sources:
                deferred.append((rrf_score, i, chunk))
                continue

            results.append({
                "text": chunk["text"],
                "source": source,
                "heading": chunk.get("heading", ""),
                "score": rrf_score,  # Note: this is now the RRF score, not BM25
            })
            seen_sources.add(source)

            if len(results) >= k:
                break

        # Fill remaining slots from deferred list
        if len(results) < k:
            for rrf_score, i, chunk in deferred:
                results.append({
                    "text": chunk["text"],
                    "source": chunk["source"],
                    "heading": chunk.get("heading", ""),
                    "score": rrf_score,
                })
                if len(results) >= k:
                    break

        return results
    
    def raw_scores(self, query):
        """Return [(index, score), ...] for every chunk, unfiltered by MIN_SCORE.

        Used by eval/runeval.py to observe the true score distribution for
        tuning MIN_SCORE against refuse vs answerable questions.
        """
        query_words = tokenize(query)
        if not query_words:
            return []
        
        scores = self.bm25.get_scores(query_words)
        ranked = sorted(
            ((i, float(s)) for i, s in enumerate(scores)),
            key=lambda x: x[1],
            reverse=True,
        )
        
        return ranked