import json
import requests

def build_context(chunks):
    """Formats chunks for the prompt."""
    context_parts = []
    for i, c in enumerate(chunks):
        context_parts.append(f"[{i+1}] Source: {c['source']}\n{c['text']}\n")
    return "\n".join(context_parts)

def call_llm(prompt):
    """Non-streaming call for eval tests."""
    response = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": "lfm3:1.7b", 
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0.0}
        }
    )
    response.raise_for_status()
    return response.json()["response"]

def stream_llm(prompt):
    """Yields chunks of the response as they arrive from Ollama."""
    try:
        response = requests.post(
            "http://localhost:11434/api/generate",
            json={
                "model": "lfm3:1.7b",
                "prompt": prompt,
                "stream": True,
                "options": {"temperature": 0.0}
            },
            stream=True
        )
        response.raise_for_status()
        for line in response.iter_lines():
            if line:
                body = json.loads(line)
                
                # Catch Ollama errors
                if "error" in body:
                    yield f"\n\n**Ollama Error:** {body['error']}"
                    break
                    
                if "response" in body:
                    yield body["response"]
                    
    except requests.exceptions.ConnectionError:
        yield "\n\n**Connection Error:** Ollama is not running. Please start it with 'ollama serve'"

def answer(question, retriever, k=3):
    """Non-streaming answer for eval tests."""
    chunks = retriever.search(question, k)
    
    if not chunks:
        return {"answer": "Not found in the docs.", "sources": []}

    context = build_context(chunks)
    
    system_prompt = """You are a helpful documentation assistant. 
Your job is to answer the user's question using the provided context.

CRITICAL RULES:
1. Use the provided context to answer the question. The question might use different words than the documentation, so look for the underlying concept.
2. If the context truly contains no information to answer the question, reply exactly with: "Not found in the docs."
3. Do not use outside knowledge. Do not hallucinate.
4. Keep the answer concise."""

    full_prompt = f"{system_prompt}\n\nCONTEXT:\n{context}\n\nQUESTION: {question}"

    try:
        text = call_llm(full_prompt)
    except Exception as e:
        return {"answer": f"LLM call failed: {str(e)}", "sources": [c["source"] for c in chunks]}

    text = text.strip()
    
    if "Not found in the docs" in text:
        return {"answer": "Not found in the docs.", "sources": []}

    sources = list(dict.fromkeys([c["source"] for c in chunks]))
    return {"answer": text, "sources": sources}

def stream_answer(question, retriever, k=3):
    """Streaming answer for the web UI."""
    chunks = retriever.search(question, k)
    
    if not chunks:
        yield json.dumps({"type": "answer", "text": "Not found in the docs."}) + "\n"
        return

    context = build_context(chunks)
    
    system_prompt = """You are a strict documentation assistant. 
Your ONLY job is to answer the user's question using the provided context.

CRITICAL RULES:
1. Use ONLY the provided context to answer.
2. If the context does not contain the answer, you MUST reply exactly with: "Not found in the docs."
3. Do not use outside knowledge. Do not guess. Do not explain why you can't answer.
4. Keep the answer concise and directly related to the question."""

    full_prompt = f"{system_prompt}\n\nCONTEXT:\n{context}\n\nQUESTION: {question}"

    # Send sources first
    sources = list(dict.fromkeys([c["source"] for c in chunks]))
    yield json.dumps({"type": "sources", "sources": sources}) + "\n"

    # Stream the text
    for token in stream_llm(full_prompt):
        yield json.dumps({"type": "answer", "text": token}) + "\n"