import os
import re
import hashlib
from pathlib import Path
from html.parser import HTMLParser

import config
import src.vector_store as vector_store
import src.openai_client as openai_client

class TextExtractParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.text_parts = []
        
    def handle_data(self, data):
        self.text_parts.append(data)
        
    def get_text(self):
        return "".join(self.text_parts)

def parse_html(file_path: Path) -> str:
    with open(file_path, "r", encoding="utf-8") as f:
        html_content = f.read()
    parser = TextExtractParser()
    parser.feed(html_content)
    text = parser.get_text()
    text = re.sub(r'\n\s*\n', '\n\n', text)
    return text.strip()

def parse_markdown(file_path: Path) -> str:
    with open(file_path, "r", encoding="utf-8") as f:
        return f.read().strip()

def chunk_text(text: str, chunk_size: int = 500, chunk_overlap: int = 50) -> list[dict]:
    chunks = []
    if not text:
        return chunks
        
    start = 0
    text_len = len(text)
    
    while start < text_len:
        end = min(start + chunk_size, text_len)
        chunk_content = text[start:end]
        
        chunks.append({
            "text": chunk_content,
            "char_start": start,
            "char_end": end
        })
        
        if end == text_len:
            break
            
        start += (chunk_size - chunk_overlap)
        
    return chunks

def get_chunk_hash(source_file: str, text: str) -> str:
    hasher = hashlib.md5()
    hasher.update(source_file.encode("utf-8"))
    hasher.update(text.encode("utf-8"))
    return hasher.hexdigest()

def ingest_file(file_path: Path, chunk_size: int = 500, chunk_overlap: int = 50) -> list[dict]:
    file_path = Path(file_path)
    ext = file_path.suffix.lower()
    
    if ext == ".md":
        content = parse_markdown(file_path)
    elif ext == ".html" or ext == ".htm":
        content = parse_html(file_path)
    else:
        raise ValueError(f"Unsupported file format: {ext}")
        
    filename = file_path.name
    raw_chunks = chunk_text(content, chunk_size, chunk_overlap)
    
    processed_chunks = []
    for idx, c in enumerate(raw_chunks):
        chunk_hash = get_chunk_hash(filename, c["text"])
        embedding = openai_client.get_embedding(c["text"])
        
        processed_chunks.append({
            "id": chunk_hash,
            "text": c["text"],
            "vector": embedding,
            "source": filename,
            "file_type": ext[1:],
            "char_start": c["char_start"],
            "char_end": c["char_end"],
            "chunk_index": idx
        })
        
    return processed_chunks

def run_ingestion_pipeline(db_type: str = None, chunk_size: int = 500, chunk_overlap: int = 50):
    if db_type is None:
        db_type = config.RAG_DB_TYPE
        
    docs_dir = config.PROJECT_DIR / "docs" / "sample_docs"
    if not docs_dir.exists():
        raise FileNotFoundError(f"Documents directory {docs_dir} not found. Run setup-dataset first.")
        
    all_chunks = []
    for file in docs_dir.iterdir():
        if file.suffix.lower() in [".md", ".html"]:
            print(f"Ingesting file: {file.name}")
            chunks = ingest_file(file, chunk_size, chunk_overlap)
            all_chunks.extend(chunks)
            
    if not all_chunks:
        print("No chunks found to ingest.")
        return
        
    if db_type == "lancedb":
        vector_store.save_lancedb(all_chunks)
    elif db_type == "qdrant":
        vector_store.save_qdrant(all_chunks)
    elif db_type == "faiss":
        vector_store.save_faiss(all_chunks)
    else:
        raise ValueError(f"Unknown database type: {db_type}")
        
    print(f"[SUCCESS] Ingestion complete for database '{db_type}'. Model: {config.RAG_EMBED_MODEL} ({config.RAG_EMBED_DIM} dimensions).")
