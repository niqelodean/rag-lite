# rag-lite

A local Retrieval-Augmented Generation (RAG) system for querying FastAPI documentation.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-API-009688)
![Ollama](https://img.shields.io/badge/Ollama-local%20LLM-black)
![RAG](https://img.shields.io/badge/Architecture-RAG-purple)

## Architecture

The pipeline downloads the FastAPI documentation, chunks it into passages, retrieves candidates with lexical and semantic search, fuses the rankings, and sends the selected context to a local language model:

```text
Ingest → Chunk → Hybrid Retrieve (BM25 + embeddings) → RRF → LLM
```

`chunk.py` writes passages to `data/chunks.json`. `retrieve.py` uses BM25 and `all-MiniLM-L6-v2` embeddings; reciprocal rank fusion (RRF) combines their rankings. Chunk embeddings are cached in `data/embeddings.npz` and rebuilt when the chunk text or embedding model changes. On `/ask`, `ask.py` sends retrieved context to Ollama using `lfm3:1.7b` by default.

## Features

- **Hybrid search:** Combines BM25 lexical matching with `all-MiniLM-L6-v2` semantic embeddings to support exact API terms and paraphrased questions.
- **Reciprocal Rank Fusion:** Merges the BM25 and semantic rankings into one result list.
- **Source diversity:** The retriever prefers one chunk per source file before returning additional chunks from a source.
- **LLM-layer refusal:** `ask.py` uses a strict prompt that tells Ollama to answer only from the supplied context and reply exactly `Not found in the docs.` when the answer is absent. The response handler normalizes that refusal and returns no sources.
- **Evaluation harness:** `eval/` contains a 50-question retrieval suite. Hybrid search scores 0.95 overall Hit@5 on the 42 answerable questions; paraphrase Hit@5 rose from 0.33 with BM25 to 0.83 with hybrid retrieval.

## Getting started

### Requirements

- Python 3.10 or newer
- Python dependencies from `requirements.txt`, including `fastapi` and `sentence-transformers`
- [Ollama](https://ollama.com/) with the `lfm3:1.7b` model for answering questions
- Internet access to download FastAPI documentation and the embedding model on first use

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

`ingest.py` downloads the English Markdown docs at the project's pinned FastAPI revision by default. The generated documentation and chunks are stored under `data/`.

Install/start Ollama and fetch the model in a separate terminal:

```bash
ollama pull lfm3:1.7b
ollama serve
```

Start the FastAPI server from the project root:

```bash
uvicorn main:app --reload
```

The app is available at [http://127.0.0.1:8000/](http://127.0.0.1:8000/); interactive API documentation is at [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).

## API and Python interface

The retriever is `Retriever(chunks_path="data/chunks.json", embedder=None, cache_path=None)`; its `search(query, k=3)` method returns ranked chunks with their text, source, heading, and RRF score. `ask.answer(question, retriever, k=3)` retrieves context and returns an answer with source paths. `ask.call_llm(prompt)` sends a prompt to the local Ollama API.

The server exposes `GET /search?q=<query>&k=3` and `POST /ask` with a JSON body such as `{"question":"How do path parameters work?","k":3}`. The `k` parameter defaults to 3.

## Evaluation

The evaluation set in `eval/questions.json` contains 50 questions: 42 answerable questions and 8 intended refusal questions. Validate the set against the indexed chunks and run retrieval evaluation from the project root:

```bash
python eval/check_questions.py
python eval/runeval.py
```

The hybrid retriever's baseline Hit@5 is **0.95** across the answerable questions. For paraphrase questions, Hit@5 improved from **0.33** with BM25 alone to **0.83** with hybrid search. These are retrieval metrics; they do not measure generated answer quality or refusal accuracy. The question set is currently marked unverified.

## Limitations

Retrieval score thresholds cannot reliably distinguish answerable from out-of-scope questions because the score distributions overlap. Hybrid retrieval also returns passages for the refusal questions in the current evaluation, so an empty retrieval result is not a dependable refusal mechanism. The app therefore asks the LLM to refuse based on the retrieved context. The prompt guides this behavior, but generated answers and refusals are not independently guaranteed by the retrieval metrics.

The first run downloads the embedding model. Ingestion needs internet access. The browser UI also loads its Markdown renderer from jsDelivr and therefore needs internet access for formatted answers.

## License

This project is licensed under the [MIT License](LICENSE). The downloaded FastAPI documentation remains subject to its own licensing terms.
