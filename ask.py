import requests

def call_llm(prompt):
    """Calls local Ollama instance."""
    response = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": "lfm3:1.7b",  # Your model
            "prompt": prompt,
            "stream": False,       # We want the whole response at once
            "options": {
                "temperature": 0.0 # CRITICAL: Forces the model to be strict
            }
        }
    )
    response.raise_for_status()
    return response.json()["response"]

def build_context(chunks):
    """Formats chunks for the prompt."""
    context_parts = []
    for i, c in enumerate(chunks):
        context_parts.append(f"[{i+1}] Source: {c['source']}\n{c['text']}\n")
    return "\n".join(context_parts)

def answer(question, retriever, k=3):
    # 1. Retrieve
    chunks = retriever.search(question, k)
    
    # 2. Short-circuit if retrieval found absolutely nothing
    if not chunks:
        return {
            "answer": "Not found in the docs.",
            "sources": [],
        }

    # 3. Build the strict prompt
    context = build_context(chunks)
    
    system_prompt = """You are a strict documentation assistant. 
Your ONLY job is to answer the user's question using the provided context.

CRITICAL RULES:
1. Use ONLY the provided context to answer.
2. If the context does not contain the answer, you MUST reply exactly with: "Not found in the docs."
3. Do not use outside knowledge. Do not guess. Do not explain why you can't answer.
4. Keep the answer concise and directly related to the question."""

    user_prompt = f"""CONTEXT:
{context}

QUESTION: {question}"""

    full_prompt = f"{system_prompt}\n\n{user_prompt}"

    # 4. Call LLM (with error handling)
    try:
        text = call_llm(full_prompt)
    except Exception as e:
        return {
            "answer": f"LLM call failed: {str(e)}",
            "sources": [c["source"] for c in chunks],
        }

    # 5. Clean up the output and handle refusals
    text = text.strip()
    
    # If the LLM refused, don't return sources (it didn't use them)
    if "Not found in the docs" in text:
        return {
            "answer": "Not found in the docs.",
            "sources": [],
        }

    # 6. Deduplicate sources for the final response
    sources = list(dict.fromkeys([c["source"] for c in chunks]))

    return {
        "answer": text,
        "sources": sources,
    }