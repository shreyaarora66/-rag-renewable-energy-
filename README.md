# RAG over Renewable Energy Docs

A Retrieval-Augmented Generation (RAG) system built end-to-end from scratch: custom chunking,
local embeddings, FAISS vector search, grounded LLM generation, a hybrid (dense + BM25) retrieval
upgrade, and a custom evaluation harness — all running fully locally and offline.

## Architecture

```
data/*.md  --chunk-->  chunk_records  --embed-->  vectors  --FAISS-->  index/
                                                                          |
query --embed--> query_vector --search--> top-k chunks --prompt--> Ollama (llama3.2:1b) --> grounded answer + citations
```

## Tech stack

- **Embeddings:** `sentence-transformers` (`all-MiniLM-L6-v2`), local/free
- **Vector search:** FAISS (`IndexFlatIP`, cosine similarity via normalized vectors)
- **Keyword search:** `rank_bm25` (BM25Okapi), fused with dense results via Reciprocal Rank Fusion
- **Generation:** Ollama running `llama3.2:1b` locally, no API cost
- **UI:** Streamlit
- **Eval:** custom-built retrieval hit-rate + LLM-as-judge faithfulness scoring

## Results

| Metric | Dense-only | Hybrid (dense + BM25) |
|---|---|---|
| Retrieval Hit Rate@4 | **100%** | 100% |
| Faithfulness rate (LLM-judged) | **60%** | 20% |

**Finding:** hybrid search matched dense-only retrieval on hit rate but did not improve — and in
this case reduced — measured faithfulness. On this small (16-chunk) corpus, `k=10` per retrieval
method covers most of the index, so RRF fusion reorders and mixes in tangentially-related chunks
rather than adding genuinely new relevant ones. This suggests hybrid search's benefit here is
corpus-scale-dependent: expected to help more on larger, noisier corpora with exact-term queries
(model numbers, codes, acronyms), but not a free win on a small, topically-clean dataset. The
project retains `hybrid_retrieve()` as a tested, documented alternative; the main app defaults to
dense-only retrieval since it measured better on this corpus.

**Faithfulness caveat:** manual inspection of judge failures found at least one false negative —
a fully correct, well-cited answer (Betz limit question) that the judge (also `llama3.2:1b`)
incorrectly marked unsupported. LLM-as-judge quality is bounded by the judge model's own
capability; a 1B-parameter local model is a weak judge even when generation quality is fine.
One genuine error was also caught: the model conflated hydropower's share of *renewable*
electricity (60%) with its share of *total global* electricity (15%) — both numbers present in
the same source chunk, so not hallucination, but a real statistic-misattribution failure mode
that a naive "did it hallucinate" check would miss.

## Project structure

```
rag-project/
├── data/                  # source markdown documents
├── src/
│   ├── chunking.py         # load + chunk documents (overlapping word windows)
│   ├── embed_store.py      # embed chunks, build/load FAISS index
│   ├── retrieval.py        # dense (FAISS) similarity search
│   ├── hybrid.py           # dense + BM25 fusion via RRF
│   ├── generation.py       # grounded prompt construction + Ollama call
│   └── pipeline.py         # retrieval + generation wiring, CLI chat loop
├── build_index_script.py   # one-off script to build the FAISS index
├── eval_questions.json     # labeled Q&A set with expected source file per question
├── evaluate.py             # retrieval hit-rate + LLM-as-judge faithfulness eval
├── app.py                  # Streamlit demo UI
└── requirements.txt
```

## Setup & running

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt

ollama pull llama3.2:1b
```

Build the index (run once, or whenever `data/` changes):
```powershell
python build_index_script.py
```

Chat via CLI:
```powershell
python -m src.pipeline
```

Run the evaluation harness:
```powershell
python evaluate.py
```

Launch the demo UI:
```powershell
streamlit run app.py
```

## Key design decisions

- **Overlapping word-based chunking** (180 words, 40-word overlap) keeps sentences that would
  otherwise be split at a chunk boundary intact.
- **Normalized embeddings + FAISS `IndexFlatIP`**: once vectors are unit-length, inner product
  equals cosine similarity, avoiding a more complex distance metric.
- **Grounded prompting**: the LLM is explicitly instructed to answer only from retrieved context,
  say "I don't have enough information" when it can't, and cite sources as `[1]`, `[2]` — reducing
  hallucination and making answers auditable back to source chunks.
- **Deterministic generation for eval** (`temperature: 0`): LLM sampling randomness makes
  faithfulness scores unreproducible run-to-run if left at default temperature; both the answer
  generation and the judge call are pinned to temperature 0 for evaluation runs.
