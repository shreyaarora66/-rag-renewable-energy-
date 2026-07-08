from rank_bm25 import BM25Okapi
from src.retrieval import load_index
from src.retrieval import retrieve as dense_retrieve

def build_bm25():
    _, chunk_records = load_index()
    tokenized = [r["text"].lower().split() for r in chunk_records]
    return BM25Okapi(tokenized), chunk_records

def hybrid_retrieve(query, k=4, rrf_k=60):
    # Dense Ranking
    dense_results = dense_retrieve(query, k=10)
    dense_rank_ids = [r["id"] for r in dense_results]

    bm25, chunk_records = build_bm25()
    scores = bm25.get_scores(query.lower().split())
    bm25_ranked = sorted(range(len(scores)), key=lambda i:scores[i], reverse=True)[:10]
    bm25_ranked_ids = [chunk_records[i]["id"] for i in bm25_ranked]
    
    fused_scores = {}
    for rank, cid in enumerate(dense_rank_ids):
        fused_scores[cid] = fused_scores.get(cid, 0) + 1/(rrf_k + rank + 1)

    for rank, cid in enumerate(bm25_ranked_ids):
        fused_scores[cid] = fused_scores.get(cid, 0) + 1/(rrf_k + rank + 1)

    top_ids = sorted(fused_scores, key=fused_scores.get, reverse=True)[:k]
    id_to_record = {r["id"]: r for r in chunk_records}
    return [id_to_record[cid] for cid in top_ids]
