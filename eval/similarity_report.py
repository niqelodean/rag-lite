"""Report how top embedding similarity differs between answerable and
should-refuse questions, to help choose MIN_SIMILARITY in retrieve.py.

Hybrid search keeps any chunk with similarity above MIN_SIMILARITY, so with
the default of 0.0 almost every query returns results and `/ask` rarely says
"Not found in the docs." This shows whether a cutoff could separate the two
groups before you pick one.

Usage (from the repository root, after ingest.py and chunk.py):
    python eval/similarity_report.py
"""
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

QUESTIONS_PATH = Path(__file__).parent / "questions.json"


def top_similarities(retriever, questions):
    """Return {"answerable": [...], "refuse": [...]} of each question's best
    chunk similarity (cosine, -1..1)."""
    groups = {"answerable": [], "refuse": []}
    for q in questions:
        sims = retriever.semantic_scores(q["question"])
        top = float(max(sims)) if len(sims) else 0.0
        groups["refuse" if q.get("should_refuse") else "answerable"].append((q["id"], top))
    return groups


def describe(pairs):
    values = [v for _, v in pairs]
    return {
        "n": len(values),
        "min": min(values),
        "median": statistics.median(values),
        "max": max(values),
    }


def verdict(groups):
    """Plain-language conclusion about whether a cutoff could separate them."""
    if not groups["answerable"] or not groups["refuse"]:
        return "Need both answerable and should-refuse questions to compare."
    ans_min = min(v for _, v in groups["answerable"])
    ref_max = max(v for _, v in groups["refuse"])
    if ref_max < ans_min:
        return (f"Clean gap: a MIN_SIMILARITY between {ref_max:.2f} and {ans_min:.2f} "
                f"would separate every question in this set.")
    return (f"Overlap: the highest should-refuse similarity ({ref_max:.2f}) is not below "
            f"the lowest answerable one ({ans_min:.2f}), so no cutoff separates them "
            f"cleanly. Refusal has to be decided later (e.g. by the LLM).")


def main():
    from retrieve import Retriever

    with open(QUESTIONS_PATH, encoding="utf-8") as f:
        questions = json.load(f)

    retriever = Retriever()
    groups = top_similarities(retriever, questions)

    for name in ("answerable", "refuse"):
        if groups[name]:
            d = describe(groups[name])
            print(f"{name:<11} n={d['n']:<3} min={d['min']:.2f} "
                  f"median={d['median']:.2f} max={d['max']:.2f}")

    print("\nshould-refuse questions, highest similarity first:")
    by_id = {q["id"]: q["question"] for q in questions}
    for qid, sim in sorted(groups["refuse"], key=lambda p: -p[1]):
        print(f"  {sim:.2f}  {qid}  {by_id[qid][:60]}")

    print("\n" + verdict(groups))


if __name__ == "__main__":
    main()
