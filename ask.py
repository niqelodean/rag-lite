import json
import requests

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

def call_llm(prompt):
    response = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": "lfm3:1.7b", 
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0.0}
        },
        timeout=60  # Added timeout
    )
    response.raise_for_status()
    return response.json()["response"]

def stream_llm(prompt):
    try:
        response = requests.post(
            "http://localhost:11434/api/generate",
            json={
                "model": "lfm3:1.7b",
                "prompt": prompt,
                "stream": True,
                "options": {"temperature": 0.0}
            },
            stream=True,
            timeout=60  # Added timeout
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

def answer(question, retriever, k=3):
    question = question.strip(' "\'')
    chunks = retriever.search(question, k)
    if not chunks:
        return {"answer": "Not found in the docs.", "sources": []}

    context = build_context(chunks)
    full_prompt = f"{SYSTEM_PROMPT}\n\nCONTEXT:\n{context}\n\nQUESTION: {question}"

    try:
        text = call_llm(full_prompt).strip()
    except Exception as e:
        return {"answer": f"LLM call failed: {str(e)}", "sources": []}

    if "Not found in the docs" in text:
        return {"answer": "Not found in the docs.", "sources": []}

    sources = list(dict.fromkeys([c["source"] for c in chunks]))
    return {"answer": text, "sources": sources}

def stream_answer(question, retriever, k=3):
    question = question.strip(' "\'')
    chunks = retriever.search(question, k)
    
    if not chunks:
        yield json.dumps({"type": "answer", "text": "Not found in the docs."}) + "\n"
        return

    context = build_context(chunks)
    full_prompt = f"{SYSTEM_PROMPT}\n\nCONTEXT:\n{context}\n\nQUESTION: {question}"

    sources = list(dict.fromkeys([c["source"] for c in chunks]))
    
    # Buffer the first few tokens to check if it's a refusal
    is_refusal = False
    buffer = ""
    token_stream = stream_llm(full_prompt)
    
    try:
        first_token = next(token_stream)
        buffer += first_token
        if buffer.strip().startswith("Not found"):
            is_refusal = True
    except StopIteration:
        pass

    if is_refusal:
        yield json.dumps({"type": "answer", "text": "Not found in the docs."}) + "\n"
        return
    
    # If we get here, it's a real answer. Send the sources first.
    yield json.dumps({"type": "sources", "sources": sources}) + "\n"
    
    # Yield the buffer and the rest of the stream
    if buffer:
        yield json.dumps({"type": "answer", "text": buffer}) + "\n"
    for token in token_stream:
        yield json.dumps({"type": "answer", "text": token}) + "\n"