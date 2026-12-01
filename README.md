# rag-lite

A local Retrieval-Augmented Generation (RAG) system for querying the [vLLM](https://github.com/vllm-project/vllm) documentation.

The corpus started as the FastAPI docs and was switched to vLLM's; the FastAPI-era question set and results are kept in `eval/archive-fastapi/`.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688)
![Ollama](https://img.shields.io/badge/Ollama-local%20LLM-black)
![RAG](https://img.shields.io/badge/Architecture-RAG-purple)

## Architecture

The pipeline downloads the vLLM documentation, chunks it into passages, retrieves candidates with lexical and semantic search, fuses the rankings, and sends the selected context to a local language model:

```text
Ingest → Chunk → Hybrid Retrieve (BM25 + embeddings) → RRF → LLM
```

`chunk.py` strips mkdocs-only syntax (front matter, include directives, comments, image lines), splits on `##`/`###` headings, breaks oversized sections on blank lines and then single lines, merges tiny pieces, and writes passages to `data/chunks.json`. `retrieve.py` uses BM25 and `all-MiniLM-L6-v2` embeddings; reciprocal rank fusion (RRF) combines their rankings. Chunk embeddings are cached in `data/embeddings.npz` and rebuilt when the chunk text or embedding model changes. On `/ask`, `ask.py` sends retrieved context to Ollama using `lfm3:1.7b` by default.

## Features

- **Hybrid search:** Combines BM25 lexical matching with `all-MiniLM-L6-v2` semantic embeddings to support exact API terms and paraphrased questions.
- **Reciprocal Rank Fusion:** Merges the BM25 and semantic rankings into one result list.
- **Source diversity:** The retriever prefers one chunk per source file before returning additional chunks from a source.
- **LLM-layer refusal:** `ask.py` uses a strict prompt that tells Ollama to answer only from the supplied context and reply exactly `Not found in the docs.` when the answer is absent. The response handler normalizes that refusal and returns no sources.
- **Evaluation harness:** `eval/` contains a 50-question retrieval suite. The vLLM question set is new and has not been baselined yet (see Evaluation); on the earlier FastAPI corpus hybrid search raised Hit@5 from 0.81 to 0.95.

## Getting started

### Requirements

- Python 3.10 or newer
- Python dependencies from `requirements.txt`, including `fastapi` (the web framework) and `sentence-transformers`
- [Ollama](https://ollama.com/) with the `lfm3:1.7b` model for answering questions
- Internet access to download the vLLM documentation and the embedding model on first use

Create and activate a virtual environment, then install the project dependencies:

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

`ingest.py` downloads the Markdown files under `docs/` of `vllm-project/vllm` at the pinned commit `203b1554d011d6cc8c7ea07c8a413340f149b70a` (override with `--ref <sha>`). It skips `*.template.md` files and keeps the `*.inc.md` fragments, which hold the real installation text. `chunk.py` then drops non-documentation folders (`api/`, `community/`, `governance/`, `examples/`). The generated documentation and chunks are stored under `data/`. After changing `--ref`, delete `data/docs/` first so files removed upstream do not linger.

Install/start Ollama and fetch the model in a separate terminal:

```bash
ollama pull lfm3:1.7b
ollama serve
```

Start the server from the project root:

```bash
uvicorn main:app --reload
```

The app is available at [http://127.0.0.1:8000/](http://127.0.0.1:8000/); interactive API documentation is at [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).

## API and Python interface

The retriever is `Retriever(chunks_path="data/chunks.json", embedder=None, cache_path=None)`; its `search(query, k=3)` method returns ranked chunks with their text, source, heading, and RRF score. `ask.answer(question, retriever, k=3)` retrieves context and returns an answer with source paths. `ask.call_llm(prompt)` sends a prompt to the local Ollama API.

The server exposes `GET /search?q=<query>&k=3` and `POST /ask` with a JSON body such as `{"question":"How do I enable prefix caching?","k":3}`. `POST /ask/stream` takes the same body and streams newline-delimited JSON (sources first, then answer tokens), which the browser UI uses. The `k` parameter defaults to 3.

## Evaluation

The evaluation set in `eval/questions.json` contains 50 questions: 42 answerable questions and 8 intended refusal questions. Validate the set against the indexed chunks and run retrieval evaluation from the project root:

```bash
python eval/check_questions.py
python eval/runeval.py
```

The vLLM questions were written against the pinned corpus and pass `check_questions.py`, but **no BM25 or hybrid baseline has been recorded for them yet**. Run `python eval/runeval.py` once with hybrid retrieval and save the output as `eval/baseline-vllm-hybrid.txt`, then compare against a BM25-only run. Flags and paths such as `--tensor-parallel-size` or `/metrics` in `must_contain` are matched as contiguous substrings. All questions are marked `verified: false` until a person reviews them.

On the earlier FastAPI corpus (archived in `eval/archive-fastapi/`), hybrid search raised Hit@5 from 0.81 to 0.95 and paraphrase Hit@5 from 0.33 to 0.83. Those numbers do not carry over to vLLM. They are retrieval metrics only; they do not measure generated answer quality or refusal accuracy.

## Limitations

Retrieval score thresholds cannot reliably distinguish answerable from out-of-scope questions because the score distributions overlap. Hybrid retrieval also returns passages for the refusal questions in the current evaluation, so an empty retrieval result is not a dependable refusal mechanism. The app therefore asks the LLM to refuse based on the retrieved context. The prompt guides this behavior, but generated answers and refusals are not independently guaranteed by the retrieval metrics.

Pages such as the CLI and engine-argument references are generated at build time from vLLM's source, and some pages pull in Python source through include directives, so that content is missing from this corpus. Chunks are capped near 1,500 characters, but `all-MiniLM-L6-v2` reads only about 256 tokens, so long chunks are only partly embedded.

The first run downloads the embedding model. Ingestion needs internet access. The browser UI also loads its Markdown renderer from jsDelivr and therefore needs internet access for formatted answers.

## License

This project is licensed under the [MIT License](LICENSE). The downloaded vLLM documentation comes from the Apache-2.0 licensed vLLM repository and remains subject to that license.
