# rag-lite

A local Retrieval-Augmented Generation (RAG) system for querying the [vLLM](https://github.com/vllm-project/vllm) documentation.

The corpus started as the FastAPI docs and was switched to vLLM's; the FastAPI-era question set and results are preserved in [`eval/archive-fastapi/`](eval/archive-fastapi/).

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688)
![Ollama](https://img.shields.io/badge/Ollama-local%20LLM-black)
![RAG](https://img.shields.io/badge/Architecture-RAG-purple)

## Architecture

The pipeline downloads the vLLM documentation, chunks it into passages, retrieves candidates with lexical and semantic search, fuses the rankings, and sends the selected context to a local language model:

```text
Ingest → Chunk → Hybrid Retrieve (BM25 + BAAI/bge-small-en-v1.5) → RRF → Rerank (ms-marco-MiniLM-L-6-v2) → Ollama (qwen2.5:3b)
```

- **[`ingest.py`](ingest.py)** downloads Markdown files under `docs/` from `vllm-project/vllm` at the pinned commit `203b1554d011d6cc8c7ea07c8a413340f149b70a` (override with `--ref <sha>`), skipping `*.template.md` scaffolding while keeping `*.inc.md` fragments, and records the commit in `data/docs_ref.txt`.
- **[`chunk.py`](chunk.py)** strips MkDocs-only syntax (front matter, `--8<--` include directives, HTML comments, image lines) while rewriting admonitions and tabs into searchable labels, drops non-doc folders (`api/`, `community/`, `governance/`, `examples/`, `mkdocs/`, `assets/`), top-level `README.md`, and `*.template.md`, splits on `##`/`###` headings (ignoring fenced code blocks), breaks long sections on blank lines then single lines (`MAX_CHARS = 1500`), merges tiny pieces (`MIN_CHARS = 150`), and writes **2,822 chunks across 243 sources** to `data/chunks.json`.
- **[`retrieve.py`](retrieve.py)** combines BM25 (`rank-bm25` with custom stopword removal, `MIN_SCORE = 1.0`) and `BAAI/bge-small-en-v1.5` cosine similarity (`MIN_SIMILARITY = 0.0`, with BGE query prefixing) via Reciprocal Rank Fusion (`RRF_K = 60`), reranks the top `10` candidates with `cross-encoder/ms-marco-MiniLM-L-6-v2` blended with RRF (`0.75` cross-encoder + `0.25` RRF), and prefers one chunk per source file before filling remaining slots. Normalized chunk embeddings and a SHA-256 fingerprint of model + chunk texts are cached in `data/embeddings.npz`.
- **[`ask.py`](ask.py)** builds numbered source context and queries local Ollama (`qwen2.5:3b`, `temperature = 0.0`, `num_predict = 256`) with a strict prompt instructing it to reply exactly `Not found in the docs.` when the answer is absent. Both `answer()` and `stream_answer()` normalize refusals and suppress sources on refusal.
- **[`main.py`](main.py) & [`index.html`](index.html)** serve the FastAPI backend and a single-page UI with streaming NDJSON responses, light/dark theme persistence, and `marked` + `DOMPurify` Markdown rendering.

## Features

- **Hybrid search:** Combines BM25 keyword matching with `BAAI/bge-small-en-v1.5` semantic embeddings to handle both exact CLI flags/env vars and paraphrased questions.
- **RRF + Cross-Encoder reranking:** Fuses BM25 and semantic rankings (`1 / (RRF_K + rank)`), blends normalized cross-encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`) and RRF scores (`0.75 / 0.25`) over the top 10 candidates, and applies source diversity deduplication.
- **Embedding cache:** Automatically reuses `data/embeddings.npz` unless the chunk texts or embedding model change.
- **Streaming & LLM-layer refusal:** `/ask/stream` buffers the opening tokens to detect refusals before emitting source citations; both `/ask` and `/ask/stream` return no sources when refusing.
- **Evaluation & test suite:** 50-question retrieval and end-to-end generation/refusal suites in `eval/` (42 answerable across 5 categories + 8 out-of-scope refusal questions) and 96 unit tests in `tests/` runnable without `torch` or `sentence-transformers`.

## Getting Started

### Requirements

- Python 3.10 or newer (CI tests on Python 3.12, 3.13, and 3.14)
- Python dependencies from [`requirements.txt`](requirements.txt)
- [Ollama](https://ollama.com/) with the `qwen2.5:3b` model pulled
- Internet access on first run to download the vLLM docs, the `BAAI/bge-small-en-v1.5` and `cross-encoder/ms-marco-MiniLM-L-6-v2` models, and `marked`/`DOMPurify` in the browser UI

Create and activate a virtual environment, then install dependencies:

```bash
python -m venv .venv

# macOS / Linux
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

Download and chunk the documentation:

```bash
python ingest.py
python chunk.py
```

If you re-run `ingest.py` with a different `--ref`, delete `data/docs/` first so upstream-deleted files do not linger.

Pull the local LLM and start Ollama in a separate terminal:

```bash
ollama pull qwen2.5:3b
ollama serve
```

Start the FastAPI server from the repository root:

```bash
uvicorn main:app --reload
```

Open [http://127.0.0.1:8000/](http://127.0.0.1:8000/) for the chat UI, or [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs) for the interactive OpenAPI docs.

## API and Python Interface

- `Retriever(chunks_path="data/chunks.json", embedder=None, cache_path=None)` in [`retrieve.py`](retrieve.py): `.search(query, k=3)` returns ranked chunks with `text`, `source`, `heading`, and `score` (RRF score).
- `answer(question, retriever, k=3)` and `stream_answer(question, retriever, k=3)` in [`ask.py`](ask.py).
- FastAPI endpoints in [`main.py`](main.py):
  - `GET /` — serves `index.html`
  - `GET /search?q=<query>&k=3` — returns ranked retrieval results
  - `POST /ask` — JSON body `{"question": "...", "k": 3}` (`question` length `1..500`, `k` in `1..10`)
  - `POST /ask/stream` — streams newline-delimited JSON (`{"type": "sources", ...}` then `{"type": "answer", ...}`)

## Testing

The unit test suite injects lightweight fake embedders and does not require `torch` or `sentence-transformers` (matching [`.github/workflows/ci.yml`](.github/workflows/ci.yml)):

```bash
pip install -r requirements-test.txt
pytest
```

All **96 tests** across [`tests/`](tests/) cover chunking, retrieval/RRF/reranking/cache invalidation, question validation, similarity reporting, ingestion path filtering, retrieval and generation evaluation scoring, and refusal handling.

## Evaluation

[`eval/questions.json`](eval/questions.json) contains **50 verified questions**: 42 answerable questions across 5 categories (`single_fact`: 18, `paraphrase`: 6, `multi_chunk`: 6, `rare_term`: 6, `ambiguous_or_short`: 6) and 8 `should_refuse` questions.

Validate the question set against `data/chunks.json` and run the evaluations from the repository root:

```bash
python eval/check_questions.py      # checks expected_sources, must_contain, topic_terms, and verification fields
python eval/runeval.py              # hybrid eval; saves eval/baseline-vllm-hybrid.txt (use --no-save to print only)
python eval/eval_generation.py      # end-to-end RAG + refusal eval against Ollama; saves eval/baseline-vllm-generation.txt
python eval/bm25_only.py            # BM25-only eval with embeddings disabled (same MIN_SCORE = 1.0)
python eval/similarity_report.py    # compares top cosine similarities for answerable vs should_refuse
```

Retrieval results on the vLLM corpus (`k = 5`, 42 answerable questions, 2,822 chunks across 243 sources):

| Metric | BM25 only* | Hybrid (BGE-small + RRF + Rerank) |
| --- | ---: | ---: |
| Hit @ 1 | 0.50 | **0.64** |
| Hit @ 3 | 0.86 | 0.83 |
| Hit @ 5 | 0.93 | **0.95** |
| MRR | 0.66 | **0.76** |
| Recall @ 5 | 0.87 | **0.91** |
| Evidence @ 5 | 0.81 | **0.88** |

*[`eval/bm25_only.py`](eval/bm25_only.py) reports the same metrics as `runeval.py` using the same chunks and `MIN_SCORE = 1.0` without loading `BAAI/bge-small-en-v1.5` or the reranker.*

Hybrid + rerank Hit@5 by category:

| Category | n | Hit@1 | Hit@3 | Hit@5 | MRR | Recall@5 | Evidence@5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `single_fact` | 18 | 0.72 | 0.94 | 1.00 | 0.84 | 0.94 | 1.00 |
| `rare_term` | 6 | 0.83 | 0.83 | 1.00 | 0.88 | 1.00 | 1.00 |
| `multi_chunk` | 6 | 0.83 | 0.83 | 1.00 | 0.87 | 0.92 | 0.83 |
| `ambiguous_or_short` | 6 | 0.50 | 0.50 | 0.67 | 0.54 | 0.67 | 0.67 |
| `paraphrase` | 6 | 0.17 | 0.83 | 1.00 | 0.49 | 0.92 | 0.67 |

Only two answerable questions miss at `k = 5` in hybrid + rerank search: `q039` (`ambiguous_or_short`) and `q042` (`ambiguous_or_short`).

**Hybrid search matches BM25 overall on this corpus.** Because many vLLM queries include exact CLI flags or environment variables, BM25 already performs strongly (and matches or edges out hybrid on `Hit@3` and `paraphrase` here). On the earlier FastAPI corpus in [`eval/archive-fastapi/`](eval/archive-fastapi/), hybrid search raised Hit@5 from 0.81 to 0.95 and paraphrase Hit@5 from 0.33 to 0.83.

**Refusal evaluation (`n = 8`):** Out-of-scope questions produce raw BM25 top scores from **9.08 to 18.36** (median **12.71**), overlapping with the lowest answerable raw BM25 score (**7.49**). `empty_rate` is `0.0`, so score thresholds cannot separate out-of-scope queries and refusal relies on the LLM prompt in [`ask.py`](ask.py).

End-to-end generation & refusal results with `qwen2.5:3b` (`k = 5`, recorded in [`eval/baseline-vllm-generation.txt`](eval/baseline-vllm-generation.txt)):

| Category | n | False Refusal | Source Hit | `must_pass` |
| --- | ---: | ---: | ---: | ---: |
| **Overall (answerable)** | 42 | 0.07 | 0.86 | 0.62 |
| `single_fact` | 18 | 0.06 | 0.89 | 0.83 |
| `rare_term` | 6 | 0.00 | 1.00 | 1.00 |
| `multi_chunk` | 6 | 0.00 | 1.00 | 0.33 |
| `paraphrase` | 6 | 0.33 | 0.67 | 0.33 |
| `ambiguous_or_short` | 6 | 0.00 | 0.67 | 0.17 |
| **`should_refuse`** | 8 | — | — | **1.00** (8/8 refused) |

## Utility Scripts

- [`scripts/try_search.py`](scripts/try_search.py) — run sample queries directly against `Retriever`
- [`scripts/inspect-chunk.py`](scripts/inspect-chunk.py) — inspect chunk count, metadata, and previews from `data/chunks.json`
- [`scripts/docs-check.py`](scripts/docs-check.py) — count downloaded `.md` files per folder in `data/docs/`
- [`scripts/bench.py`](scripts/bench.py) — benchmark Ollama generation speed/latency against a running local server
- [`scripts/check_misses.py`](scripts/check_misses.py) — show the top-5 retrieved sources for given question IDs (`python scripts/check_misses.py q020 q021`)
- [`scripts/review_questions.py`](scripts/review_questions.py) — print each question beside the evidence in its expected sources, to check labels before marking them verified

## Limitations

- **Threshold overlap:** Raw BM25 scores for answerable and out-of-scope questions overlap, so retrieval always returns passages and refusal depends on the LLM prompt (not independently measured by retrieval metrics).
- **Build-time generated docs:** Pages generated at vLLM build time (such as CLI/engine-argument references or Python source includes) are absent from the static Markdown snapshot.
- **Embedding window:** Chunks are capped at `1,500` characters (`chunk.py`) to fit comfortably within `BAAI/bge-small-en-v1.5`'s 512-token `max_seq_length` without splitting multi-sentence evidence across chunks.
- **Network requirements:** First-time ingestion, first-time model download, and the browser UI's jsDelivr scripts (`marked`, `DOMPurify`) require internet access.

## License

This project is licensed under the [MIT License](LICENSE). The downloaded vLLM documentation comes from the Apache-2.0 licensed vLLM repository and remains subject to that license.
