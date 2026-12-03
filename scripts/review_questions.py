"""Print eval questions next to the evidence in their expected sources, so a
person can check each label before setting `verified: true`.

For every answerable question it shows the question, the expected sources, and
the passage around each `must_contain` term in those sources. No model or
internet is needed.

Usage (from the project root, after ingest.py and chunk.py):
    python scripts/review_questions.py            # all answerable questions
    python scripts/review_questions.py q007 q015  # only these
"""
import json
import sys
from pathlib import Path

CHUNKS = Path("data/chunks.json")
QUESTIONS = Path("eval/questions.json")
WINDOW = 160


def snippet(text, term):
    i = text.lower().find(term.lower())
    if i < 0:
        return None
    start = max(0, i - WINDOW // 2)
    return text[start:i + len(term) + WINDOW // 2].replace("\n", " ").strip()


def main(ids):
    chunks = json.loads(CHUNKS.read_text(encoding="utf-8"))
    questions = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    for q in questions:
        if q.get("should_refuse") or (ids and q["id"] not in ids):
            continue
        print(f"\n{'=' * 72}\n{q['id']} [{q['category']}] verified={q.get('verified')}")
        print(f"Q: {q['question']}")
        for src in q["expected_sources"]:
            print(f"  source: {src}")
            for term in q["must_contain"]:
                found = None
                for c in chunks:
                    if c["source"] == src:
                        found = snippet(c["text"], term)
                        if found:
                            break
                print(f"    '{term}': ...{found}..." if found else f"    '{term}': NOT IN THIS SOURCE")
        print("  Check: does the source really answer the question? Is it the best page?")


if __name__ == "__main__":
    main(set(sys.argv[1:]))
