import json 
from src.retrieval import retrieve
from src.generation import generate_answer 
import requests 

def hit_rate_at_k(eval_set, k=4):
    hits = 0
    for item in eval_set:
        chunks = retrieve(item["question"], k=k)
        sources = {c["source"] for c in chunks}

        if item["expected_source"] in sources:
            hits+=1
    
    return hits/ len(eval_set)

def judge_faithfulness(question, answer, chunks):
    """Ask the LLM to judge if the answer is faithful to the retrieved contetxt"""
    context = "\n\n".join(c["text"] for c in chunks)
    judge_prompt = f""" Context:
    {context}

    Question: {question}
    Answer given:{answer}

    Is the answer fully supported by the context above? Reply with exactly one word: YES or NO."""

    response = requests.post("http://localhost:11434/api/generate", json={
        "model": "llama3.2:1b",
        "prompt": judge_prompt,
        "stream": False,
        "options": {"temperature": 0}
    })
    verdict = response.json()["response"].strip().upper()
    return verdict.startswith("YES")

def run_evaluation(path="eval_questions.json", k=4):
    eval_set = json.load(open(path))

    print(f"Retrieval Hit Rate@{k}: {hit_rate_at_k(eval_set, k):.2%}")

    faithful_count = 0

    for item in eval_set:
       chunks = retrieve(item["question"], k=k)
       answer = generate_answer(item["question"], chunks)
       is_faithful = judge_faithfulness(item["question"], answer, chunks)
       faithful_count += is_faithful
       print(f"- Q: {item['question']}\n  Faithful: {is_faithful}")

    print(f"\nFaithfulness rate: {faithful_count/len(eval_set):.2%}")

if __name__ == "__main__":
    run_evaluation()