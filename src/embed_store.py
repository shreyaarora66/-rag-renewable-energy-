from sentence_transformers import SentenceTransformer

_model = None

def get_model():
    global _model
    if _model is None:
        _model = SentenceTransformer("all-MiniLM-L6-v2")

    return _model


def embed_text(texts):
    """ Returns a numpy array of shape (len(texts), 384)"""
    model = get_model()
    embeddings = model.encode(texts, normalize_embeddings=True, show_progress_bar = True)
    return embeddings

import faiss 
import numpy as np
import pickle
import os

INDEX_DIR = "index"

def build_index(chunk_records):
    texts = [r["text"] for r in chunk_records]
    embeddings = embed_text(texts)

    dim = embeddings.shape[1]
    # inner product = cosine similarity if vectors are normalized
    index = faiss.IndexFlatIP(dim) 
    index.add(np.array(embeddings, dtype="float32"))

    os.makedirs(INDEX_DIR, exist_ok = True)
    faiss.write_index(index, os.path.join(INDEX_DIR, "index.faiss"))

    with open(os.path.join(INDEX_DIR, "metadata.pkl"), "wb") as f:
        pickle.dump(chunk_records, f)

    return index, chunk_records
