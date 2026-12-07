# rag-lite

A local Retrieval-Augmented Generation (RAG) assistant for the [vLLM documentation](https://github.com/vllm-project/vllm). It combines keyword and semantic search, then asks a local Ollama model to answer from the retrieved passages. Use it through a browser chat UI, a JSON API, or Python.

![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue)
![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688)
![Ollama](https://img.shields.io/badge/LLM-Ollama-black)

## How it works

```text
vLLM Markdown
    → clean and chunk
    → BM25 + BGE embeddings
    → Reciprocal Rank Fusion
    → cross-encoder reranking
    → Ollama (qwen2.5:3b)
```

- **Ingestion:** [`ingest.py`](ingest.py) downloads the vLLM documentation at a pinned commit (`203b1554d011d6cc8c7ea07c8a413340f149b70a` by default) into `data/docs/`.
- **Chunking:** [`chunk.py`](chunk.py) cleans MkDocs-specific markup and creates searchable passages in `data/chunks.json`.
- **Retrieval:** [`retrieve.py`](retrieve.py) fuses BM25 keyword results and `BAAI/bge-small-en-v1.5` semantic results, reranks the top candidates with `cross-encoder/ms-marco-MiniLM-L-6-v2`, and favors results from distinct source files. Embeddings are cached in `data/embeddings.npz`.
- **Answering:** [`ask.py`](ask.py) sends retrieved context to Ollama. If the context does not answer the question, the model is instructed to respond `Not found in the docs.` and no sources are returned.
- **Web app:** [`main.py`](main.py) serves a FastAPI API and the browser UI in [`index.html`](index.html).

## Get started

### Requirements

- Python 3.10+
- [Ollama](https://ollama.com/) with `qwen2.5:3b`
- Internet access for downloading the documentation and model weights on first use; the browser UI also loads `marked` and `DOMPurify` from jsDelivr.

Create an environment and install the app dependencies:

```bash
python -m venv .venv

# macOS / Linux
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

Download and prepare the documentation:

```bash
python ingest.py
python chunk.py
```

To ingest a different vLLM revision, pass a Git ref or commit SHA:

```bash
python ingest.py --ref <ref-or-sha>
python chunk.py
```

If re-ingesting an older snapshot, remove `data/docs/` first so files deleted upstream do not remain in the local corpus.

In another terminal, start Ollama and pull the model:

```bash
ollama pull qwen2.5:3b
ollama serve
```

Start the app from the repository root:

```bash
uvicorn main:app --reload
```

Open [http://127.0.0.1:8000/](http://127.0.0.1:8000/) for the chat UI or [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs) for interactive API documentation.

## API

| Route | Description |
| --- | --- |
| `GET /` | Serves the chat UI |
| `GET /search?q=<query>&k=3` | Returns ranked passages with their source, heading, and score |
| `POST /ask` | Returns an answer and its source files |
| `POST /ask/stream` | Streams answer events as newline-delimited JSON (NDJSON) |

Both `POST` routes accept a JSON body. `question` must contain 1–500 characters; `k` is optional and must be between 1 and 10 (default: 3).

```json
{
  "question": "How do I configure tensor parallelism?",
  "k": 3
}
```

`/ask` returns `{"answer": "...", "sources": [...]}`. `/ask/stream` emits NDJSON events: a `sources` event followed by `answer` events, or just an `answer` event if the model refuses. A refusal is returned as `Not found in the docs.` with no sources.

## Use the Python interface

```python
from ask import answer
from retrieve import Retriever

retriever = Retriever()
results = retriever.search("How do I configure tensor parallelism?", k=3)
response = answer("How do I configure tensor parallelism?", retriever, k=3)
```

`Retriever.search()` returns a list of passages containing `text`, `source`, `heading`, and `score`. The score is the fused/reranked retrieval score, not a probability.

## Tests

The unit tests use lightweight fake embedders, so they do not need PyTorch or `sentence-transformers`:

```bash
pip install -r requirements-test.txt
pytest
```

CI runs the suite on Python 3.12, 3.13, and 3.14. See [`.github/workflows/ci.yml`](.github/workflows/ci.yml).

## Evaluation

[`eval/questions.json`](eval/questions.json) contains 50 questions: 42 answerable questions across five categories and 8 out-of-scope questions that should be refused.

Run the retrieval evaluation and validate the question set:

```bash
python eval/check_questions.py
python eval/runeval.py
python eval/bm25_only.py
python eval/similarity_report.py
```

The retrieval evaluator reports Hit@k, MRR, Recall@5, and evidence coverage, and saves its report to [`eval/baseline-vllm-hybrid.txt`](eval/baseline-vllm-hybrid.txt). Add `--no-save` to print without updating the report.

Run the end-to-end generation evaluation against Ollama:

```bash
python eval/eval_generation.py --k 5
```

This evaluates all questions and saves [`eval/baseline-vllm-generation.txt`](eval/baseline-vllm-generation.txt). For a short smoke run, use `python eval/eval_generation.py --limit 5 --no-save`.

### Recorded results

Retrieval results on the pinned vLLM corpus (`k = 5`, 42 answerable questions):

| Metric | BM25 only | Hybrid + reranker |
| --- | ---: | ---: |
| Hit@1 | 0.50 | **0.64** |
| Hit@3 | **0.86** | 0.83 |
| Hit@5 | 0.93 | **0.95** |
| MRR | 0.66 | **0.76** |
| Recall@5 | 0.87 | **0.91** |
| Evidence@5 | 0.81 | **0.88** |

With `qwen2.5:3b` and `k = 5`, the recorded generation evaluation has a 0.86 source-hit rate and 8/8 correct refusals for out-of-scope questions. Results depend on the corpus, model, and question set; consult the reports above for details.

## Limitations

- Retrieval score thresholds do not reliably distinguish answerable from out-of-scope questions in the evaluated set. Refusal therefore relies on the model prompt, not a separate retrieval confidence check.
- Some vLLM pages are generated at build time or pulled from source-code includes, so they may not be present in the static Markdown corpus.
- The browser UI needs an internet connection to load its Markdown renderer and sanitizer from jsDelivr.

## Utility scripts

- [`scripts/try_search.py`](scripts/try_search.py) — try retrieval queries directly
- [`scripts/inspect-chunk.py`](scripts/inspect-chunk.py) — inspect the generated chunks
- [`scripts/docs-check.py`](scripts/docs-check.py) — count downloaded Markdown files by folder
- [`scripts/bench.py`](scripts/bench.py) — benchmark generation latency against Ollama
- [`scripts/check_misses.py`](scripts/check_misses.py) — inspect retrieval misses by question ID
- [`scripts/review_questions.py`](scripts/review_questions.py) — review question labels against their evidence

## License

This project is licensed under the [MIT License](LICENSE). The downloaded vLLM documentation remains subject to the Apache-2.0 license of the [vLLM project](https://github.com/vllm-project/vllm).
