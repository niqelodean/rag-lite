import json
import requests

LLM_MODEL = "qwen2.5:3b"

# Centralized prompt so /ask and /ask/stream never mismatch
SYSTEM_PROMPT = """You are a strict documentation assistant. 
Your ONLY job is to answer the user's question using the provided context.

CRITICAL RULES:
1. Use ONLY the provided context to answer.
2. If the context does not contain the answer, you MUST reply exactly with: "Not found in the docs."
3. Do not use outside knowledge. Do not guess. Do not explain why you can't answer.
4. Keep the answer concise and directly related to the question."""

def build_context(chunks):
    context_parts = []
    for i, c in enumerate(chunks):
        context_parts.append(f"[{i+1}] Source: {c['source']}\n{c['text']}\n")
    return "\n".join(context_parts)

def call_llm(prompt, model=LLM_MODEL, think=None):
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0.0, "num_predict": 256},
    }
    if think is not None:
        payload["think"] = think
    response = requests.post(
        "http://localhost:11434/api/generate",
        json=payload,
        timeout=180
    )
    response.raise_for_status()
    return response.json()["response"]

def stream_llm(prompt, model=LLM_MODEL, think=None):
    try:
        payload = {
            "model": model,
            "prompt": prompt,
            "stream": True,
            "options": {"temperature": 0.0, "num_predict": 256},
        }
        if think is not None:
            payload["think"] = think
        response = requests.post(
            "http://localhost:11434/api/generate",
            json=payload,
            stream=True,
            timeout=180
        )
        response.raise_for_status()
        for line in response.iter_lines():
            if line:
                body = json.loads(line)
                if "error" in body:
                    yield f"\n\n**Ollama Error:** {body['error']}"
                    break
                if "response" in body:
                    yield body["response"]
    except requests.exceptions.ConnectionError:
        yield "\n\n**Connection Error:** Ollama is not running."

def answer(question, retriever, k=3, model=LLM_MODEL, think=None):
    question = question.strip(' "\'')
    chunks = retriever.search(question, k)
    if not chunks:
        return {"answer": "Not found in the docs.", "sources": []}

    context = build_context(chunks)
    full_prompt = f"{SYSTEM_PROMPT}\n\nCONTEXT:\n{context}\n\nQUESTION: {question}"

    try:
        if model == LLM_MODEL and think is None:
            raw = call_llm(full_prompt)
        elif think is None:
            raw = call_llm(full_prompt, model=model)
        else:
            raw = call_llm(full_prompt, model=model, think=think)
        text = raw.strip()
    except Exception as e:
        return {"answer": f"LLM call failed: {str(e)}", "sources": []}

    if is_refusal(text):
        return {"answer": REFUSAL, "sources": []}

    sources = list(dict.fromkeys([c["source"] for c in chunks]))
    return {"answer": text, "sources": sources}

REFUSAL = "Not found in the docs."


def is_refusal(text):
    """True if the model's reply is the refusal sentence (ignoring case, quotes
    and surrounding whitespace). Anything after the sentence is ignored."""
    cleaned = text.strip().strip("\"'`*").strip().lower()
    return cleaned.startswith(REFUSAL.lower().rstrip("."))


def stream_answer(question, retriever, k=3, model=LLM_MODEL):
    question = question.strip(' "\'')
    chunks = retriever.search(question, k)

    if not chunks:
        yield json.dumps({"type": "answer", "text": REFUSAL}) + "\n"
        return

    context = build_context(chunks)
    full_prompt = f"{SYSTEM_PROMPT}\n\nCONTEXT:\n{context}\n\nQUESTION: {question}"
    sources = list(dict.fromkeys([c["source"] for c in chunks]))

    # Ollama streams a few characters at a time ("Not", " found", ...), so a
    # single token can't reveal a refusal. Hold back tokens until there is
    # enough text to tell, then decide before sending sources.
    token_stream = stream_llm(full_prompt) if model == LLM_MODEL else stream_llm(full_prompt, model=model)
    held = []
    held_text = ""
    for token in token_stream:
        held.append(token)
        held_text += token
        if len(held_text.strip()) >= len(REFUSAL) + 2:
            break

    if is_refusal(held_text):
        yield json.dumps({"type": "answer", "text": REFUSAL}) + "\n"
        return

    yield json.dumps({"type": "sources", "sources": sources}) + "\n"
    for token in held:
        yield json.dumps({"type": "answer", "text": token}) + "\n"
    for token in token_stream:
        yield json.dumps({"type": "answer", "text": token}) + "\n"
