import json
import sys
from pathlib import Path

# Add root to path so we can import from retrieve.py
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from retrieve import Retriever, tokenize, MIN_SCORE
from eval.runeval import score_question, summarise_answerable

class BM25OnlyRetriever(Retriever):
    def __init__(self, chunks_path="data/chunks.json"):
        # We override __init__ to load ONLY BM25. No MiniLM. No embeddings.
        import json
        from rank_bm25 import BM25Okapi
        
        with open(chunks_path, encoding="utf-8") as f:
            self.chunks = json.load(f)
            
        word_lists = [tokenize(chunk["text"]) for chunk in self.chunks]
        self.bm25 = BM25Okapi(word_lists)

    def search(self, query, k=3):
        query_words = tokenize(query)
        if not query_words or k <= 0:
            return []

        bm25_ranked = [i for i, score in self.raw_scores(query) if score >= MIN_SCORE]

        results = []
        seen_sources = set()
        deferred = []

        for i in bm25_ranked:
            chunk = self.chunks[i]
            if chunk["source"] in seen_sources:
                deferred.append(i)
                continue
            seen_sources.add(chunk["source"])
            results.append(self._result(chunk, 1.0)) # Score doesn't matter for eval
            if len(results) >= k: return results

        for i in deferred:
            results.append(self._result(self.chunks[i], 1.0))
            if len(results) >= k: break

        return results

def main():
    print("Running BM25-ONLY Evaluation...")
    with open("eval/questions.json") as f:
        questions = json.load(f)

    retriever = BM25OnlyRetriever()
    rows = [score_question(q, retriever) for q in questions]
    
    answerable_rows = [r for r in rows if not r.get("should_refuse")]
    overall = summarise_answerable(answerable_rows)

    print("\nANSWERABLE QUESTIONS (BM25 ONLY)")
    hdr = f"{'category':<22} {'n':>4} {'h@1':>6} {'h@3':>6} {'h@5':>6} {'mrr':>6} {'r@5':>6} {'ev@5':>6}"
    print(hdr)
    print("-" * len(hdr))

    def _fmt(v):
        return f"{v:.2f}" if isinstance(v, float) else ("-" if v is None else str(v))

    print(f"{'overall':<22} {overall['n']:>4} {_fmt(overall['hit@1']):>6} {_fmt(overall['hit@3']):>6} "
          f"{_fmt(overall['hit@5']):>6} {_fmt(overall['mrr']):>6} "
          f"{_fmt(overall['recall@5']):>6} {_fmt(overall['evidence@5']):>6}")
          
    categories = sorted({r["category"] for r in rows if r.get("category") and r["category"] != "should_refuse"})
    for cat in categories:
        s = summarise_answerable([r for r in rows if r["category"] == cat])
        print(f"{cat:<22} {s['n']:>4} {_fmt(s['hit@1']):>6} {_fmt(s['hit@3']):>6} "
              f"{_fmt(s['hit@5']):>6} {_fmt(s['mrr']):>6} "
              f"{_fmt(s['recall@5']):>6} {_fmt(s['evidence@5']):>6}")

if __name__ == "__main__":
    main()