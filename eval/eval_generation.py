"""End-to-end generation and refusal eval harness for rag-lite.

Usage:
    python eval/eval_generation.py                 # also saves eval/baseline-vllm-generation.txt
    python eval/eval_generation.py --k 5           # retrieve top-5 chunks per question
    python eval/eval_generation.py --limit 5 --no-save  # quick smoke run
"""
import argparse
import contextlib
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from retrieve import EMBEDDING_MODEL, RERANKER_MODEL, RERANK_CANDIDATES, RERANK_WEIGHT, Retriever

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ask import LLM_MODEL, answer, is_refusal
from eval.runeval import _Tee, _phrase_match
from retrieve import EMBEDDING_MODEL, RERANKER_MODEL, Retriever

DEFAULT_K = 3
QUESTIONS_PATH = Path(__file__).parent / "questions.json"
ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = Path(__file__).parent / "baseline-vllm-generation.txt"


def _build_retriever():
    return Retriever()


def score_generation(q, retriever, k=DEFAULT_K, answer_fn=answer, model=LLM_MODEL, think=None):
    """Run full RAG (retrieve + LLM) for one question and score the answer."""
    qid = q["id"]
    expected = q.get("expected_sources") or []
    must = q.get("must_contain") or []
    should_refuse = q.get("should_refuse", False)

    try:
        if model == LLM_MODEL and think is None:
            resp = answer_fn(q["question"], retriever, k)
        elif think is None:
            resp = answer_fn(q["question"], retriever, k, model=model)
        else:
            resp = answer_fn(q["question"], retriever, k, model=model, think=think)
    except Exception as e:
        return {"id": qid, "category": q.get("category", "?"), "error": str(e)}

    text = resp.get("answer", "")
    if text.startswith("LLM call failed:"):
        return {"id": qid, "category": q.get("category", "?"), "error": text}

    sources = resp.get("sources") or []
    refused = is_refusal(text)

    row = {
        "id": qid,
        "category": q.get("category", "uncategorized"),
        "should_refuse": should_refuse,
        "refused": refused,
        "answer": text,
        "sources": sources,
    }

    if should_refuse:
        row["refusal_correct"] = refused
        return row

    row["false_refusal"] = refused
    row["source_hit"] = any(s in expected for s in sources) if expected else None

    if must:
        if refused:
            row["must_contain_pass"] = False
            row["must_contain_rate"] = 0.0
        else:
            hits = [1 if _phrase_match(term, text) else 0 for term in must]
            row["must_contain_pass"] = all(hits)
            row["must_contain_rate"] = sum(hits) / len(must)
    else:
        row["must_contain_pass"] = None
        row["must_contain_rate"] = None

    return row


def _mean(vals):
    vals = [v for v in vals if v is not None]
    return round(mean(vals), 3) if vals else None


def _format_duration(seconds):
    seconds = max(0, int(round(seconds)))
    mins, secs = divmod(seconds, 60)
    if mins == 0:
        return f"{secs}s"
    return f"{mins}m {secs:02d}s"


def summarise_answerable_gen(subset):
    """Aggregate answerability metrics over answerable rows."""
    ans = [r for r in subset if not r.get("should_refuse") and not r.get("error")]
    if not ans:
        return {"n": 0}
    return {
        "n": len(ans),
        "false_refusal": _mean(r.get("false_refusal") for r in ans),
        "source_hit": _mean(r.get("source_hit") for r in ans),
        "must_pass": _mean(r.get("must_contain_pass") for r in ans),
        "must_rate": _mean(r.get("must_contain_rate") for r in ans),
    }


def summarise_refuse_gen(subset):
    """Aggregate refusal accuracy over out-of-scope rows."""
    ref = [r for r in subset if r.get("should_refuse") and not r.get("error")]
    if not ref:
        return {"n": 0}
    correct = sum(1 for r in ref if r.get("refusal_correct"))
    return {
        "n": len(ref),
        "refusal_correct": correct,
        "refusal_accuracy": round(correct / len(ref), 3),
    }


def _sha256(path):
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except OSError:
        return "unavailable (run chunk.py first)"


def provenance_header(n_questions, k, model=LLM_MODEL):
    ref_file = ROOT / "data" / "docs_ref.txt"
    ref = ref_file.read_text().strip() if ref_file.exists() else "unknown"
    return "\n".join([
        "RAG-lite generation & refusal evaluation",
        "========================================",
        f"Run at: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
        f"Questions: {n_questions} (eval/questions.json)",
        f"Retriever: BM25 + {EMBEDDING_MODEL} + {RERANKER_MODEL}, k={k}",
        f"Rerank: candidates={RERANK_CANDIDATES}, weight={RERANK_WEIGHT}",
        f"Generator: Ollama {model} (temperature=0.0, num_predict=256, timeout=180)",
        f"Docs ref: {ref}",
        f"data/chunks.json SHA-256: {_sha256(ROOT / 'data' / 'chunks.json')}",
        "",
        "",
    ])

def _run(k=DEFAULT_K, limit=None, model=LLM_MODEL, think=None):
    with open(QUESTIONS_PATH, encoding="utf-8") as f:
        questions = json.load(f)
    if limit is not None:
        questions = questions[:limit]

    retriever = _build_retriever()
    total = len(questions)
    rows = []
    start = time.monotonic()

    for idx, q in enumerate(questions, start=1):
        rows.append(score_generation(q, retriever, k=k, model=model, think=think))
        elapsed = time.monotonic() - start
        remaining = total - idx
        eta = (elapsed / idx) * remaining
        print(
            f"[{idx}/{total}] {q['id']} | {remaining} remaining | "
            f"elapsed {_format_duration(elapsed)} | ETA {_format_duration(eta)}",
            file=sys.stderr,
            flush=True,
        )

    categories = sorted({r["category"] for r in rows if r.get("category")})
    answerable_rows = [r for r in rows if not r.get("should_refuse")]
    refuse_rows = [r for r in rows if r.get("should_refuse")]

    overall = summarise_answerable_gen(answerable_rows)
    refuse = summarise_refuse_gen(refuse_rows)

    print("ANSWERABLE QUESTIONS (End-to-End)")
    hdr = f"{'category':<22} {'n':>4} {'false_ref':>10} {'src_hit':>8} {'must_pass':>10} {'must_rate':>10}"
    print(hdr)
    print("-" * len(hdr))

    def _fmt(v):
        return f"{v:.2f}" if isinstance(v, float) else ("-" if v is None else str(v))

    if overall["n"]:
        print(
            f"{'overall':<22} {overall['n']:>4} {_fmt(overall['false_refusal']):>10} "
            f"{_fmt(overall['source_hit']):>8} {_fmt(overall['must_pass']):>10} "
            f"{_fmt(overall['must_rate']):>10}"
        )
    for cat in categories:
        if cat == "should_refuse":
            continue
        s = summarise_answerable_gen([r for r in rows if r["category"] == cat])
        if s["n"] == 0:
            continue
        print(
            f"{cat:<22} {s['n']:>4} {_fmt(s['false_refusal']):>10} "
            f"{_fmt(s['source_hit']):>8} {_fmt(s['must_pass']):>10} "
            f"{_fmt(s['must_rate']):>10}"
        )

    if refuse["n"]:
        print("\nSHOULD_REFUSE (LLM Refusal)")
        print(
            f"  n={refuse['n']}  refused_correctly={refuse['refusal_correct']}/{refuse['n']}  "
            f"refusal_accuracy={refuse['refusal_accuracy']:.2f}"
        )
        failed_refusals = [r for r in refuse_rows if not r.get("error") and not r.get("refusal_correct")]
        if failed_refusals:
            print("  Hallucinated / failed to refuse:")
            for r in failed_refusals:
                snippet = r["answer"].replace("\n", " ")[:120]
                print(f"    {r['id']}: {snippet}")

    failed_ans = [
        r for r in answerable_rows
        if not r.get("error") and (r.get("false_refusal") or r.get("must_contain_pass") is False)
    ]
    if failed_ans:
        print(f"\nAnswerable misses / false refusals ({len(failed_ans)}):")
        for r in failed_ans:
            tag = "FALSE_REFUSAL" if r.get("false_refusal") else "MISSING_TERMS"
            print(f"  {r['id']:<8} [{r['category']:<20}] {tag}")

    errors = [r for r in rows if r.get("error")]
    if errors:
        print(f"\nErrors ({len(errors)}):")
        for r in errors:
            print(f"  {r['id']}: {r['error']}")

    return len(questions)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=DEFAULT_K, help="chunks to retrieve per question")
    ap.add_argument("--model", default=LLM_MODEL, help="Ollama model name to evaluate")
    ap.add_argument("--no-think", action="store_true", help="send think=false to Ollama")
    ap.add_argument("--limit", type=int, default=None, help="only evaluate the first N questions")
    ap.add_argument("--out", default=str(DEFAULT_OUT), help="where to save the report")
    ap.add_argument("--no-save", action="store_true", help="print only, write no file")
    args = ap.parse_args()

    think = False if args.no_think else None
    tee = _Tee(sys.stdout)
    with contextlib.redirect_stdout(tee):
        n_questions = _run(k=args.k, limit=args.limit, model=args.model, think=think)

    if not args.no_save:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(provenance_header(n_questions, args.k, model=args.model))
            f.write("".join(tee.parts))
        print(f"\nSaved report to {args.out}")


if __name__ == "__main__":
    main()
