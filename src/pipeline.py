from src.retrieval import retrieve 
from src. generation import generate_answer 

def answer_question(query, k=4, verbose=True):
    chunks = retrieve(query, k=k)
    answer = generate_answer(query, chunks)
    if verbose:
        print("\n--- Retrieved Chunks ---")
        for i,c in enumerate(chunks):
            print(f"[{i+1}] {c['source']} (score = {c['score']:.3f})")
    return answer, chunks

if __name__ == "__main__":
    print("RAG over renewable energy docs. Type 'exit' to quit.")
    while True:
        q = input("\nAsk: ")
        if q.lower() == "exit":
            break
        answer, _ = answer_question(q)
        print("\nAnswer:", answer)