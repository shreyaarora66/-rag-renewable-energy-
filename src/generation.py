import requests

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "llama3.2:1b"

def build_prompt(query, retrieved_chunks):
    context_block = "\n\n".join(
        f"[{i+1}] (source: {c['source']})\n{c['text']}"
        for i, c in enumerate(retrieved_chunks)
    )
    return f"""You are a helpful assistant. Answer the question ONLY using the context below.
If the answer is not contained in the context, say "I don't have enough information to answer that."
Cite sources using [1], [2], etc. matching the context numbers.

Context:
{context_block}

Question: {query}

Answer:"""

def generate_answer(query, retrieved_chunks):
    prompt = build_prompt(query, retrieved_chunks)
    response = requests.post(OLLAMA_URL, json={
        "model": MODEL_NAME,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0},
    })
    response.raise_for_status()
    return response.json()["response"]
