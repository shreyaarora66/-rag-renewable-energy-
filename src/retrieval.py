import numpy as np 
import faiss 
import pickle
import os 
from src.embed_store import embed_text

INDEX_DIR = "index"

def load_index():
    index = faiss.read_index(os.path.join(INDEX_DIR, "index.faiss"))
    with open(os.path.join(INDEX_DIR, "metadata.pkl"), "rb") as f:
        chunk_records = pickle.load(f)
    return index, chunk_records

def retrieve(query, k=4):
    index, chunk_records = load_index()
    query_vec = embed_text([query])
    scores, indices = index.search(np.array(query_vec, dtype="float32"),k)   
    
    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx == -1:
            continue
        record = chunk_records[idx]
        results.append({**record, "score": float(score)})

    return results