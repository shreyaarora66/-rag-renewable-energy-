from src.chunking import build_chunk_records
from src.embed_store import build_index

records = build_chunk_records("data")
build_index(records)
print(f"Indexed {len(records)} chunks.")
