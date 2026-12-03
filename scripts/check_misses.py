"""Show what the retriever actually returns for chosen eval questions.

Usage (from the project root):
    python scripts/check_misses.py q020 q021 q042
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from retrieve import Retriever


def main(ids):
    questions = json.loads(Path("eval/questions.json").read_text(encoding="utf-8"))
    wanted = [q for q in questions if q["id"] in ids and not q.get("should_refuse")]
    if not wanted:
        print("No matching answerable question IDs. Example: q020 q021")
        return

    retriever = Retriever()
    for q in wanted:
        print(f"\n{'=' * 60}")
        print(f"ID: {q['id']}  [{q['category']}]")
        print(f"Question: {q['question']}")
        print(f"Expected sources: {q['expected_sources']}")
        print("-" * 60)
        for i, hit in enumerate(retriever.search(q["question"], k=5), 1):
            mark = "*" if hit["source"] in q["expected_sources"] else " "
            print(f" {mark}{i}. {hit['source']} (score: {hit['score']:.3f})")


if __name__ == "__main__":
    main(set(sys.argv[1:]))
