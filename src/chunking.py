import os
import glob

def load_documents(data_dir = "data"):
    docs = []
    for path in glob.glob(os.path.join(data_dir, "*.md")):
        with open(path, "r",encoding="utf-8") as f:
            docs.append({"source": os.path.basename(path), "text":f.read()})
    return docs        

def chunk_text(text, chunk_size=180, overlap=40):
    """ Split text into overlapping chunks by word cout."""
    words = text.split();
    chunks = []
    start = 0;
    
    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        chunks.append(chunk)

        if end >= len(words):
            break
        start = end - overlap 
    
    return chunks

def build_chunk_records(data_dir = "data"):
    """ Returns list dicts: {id, source, text}"""
    records = []

    for doc in load_documents(data_dir):
        for i,chunk in enumerate(chunk_text(doc["text"])):
            records.append({
                "id": f"{doc["source"]}_{i}",
                "source":doc["source"],
                "text": chunk
            })

    return records
