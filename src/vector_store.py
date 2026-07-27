import os
import uuid
import json
import numpy as np
import pyarrow as pa
import lancedb
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct, Filter, FieldCondition, MatchValue
import faiss
from pathlib import Path
import sys

# Add project root to sys.path
sys.path.append(str(Path(__file__).resolve().parent.parent))

import config

def get_lancedb_table():
    db = lancedb.connect(config.LANCE_DB_PATH)
    table_name = "chunks"
    
    schema = pa.schema([
        pa.field("id", pa.string()),
        pa.field("text", pa.string()),
        pa.field("vector", pa.list_(pa.float32(), config.RAG_EMBED_DIM)),
        pa.field("source", pa.string()),
        pa.field("file_type", pa.string()),
        pa.field("char_start", pa.int32()),
        pa.field("char_end", pa.int32()),
        pa.field("chunk_index", pa.int32())
    ])
    
    if table_name in db.table_names():
        return db.open_table(table_name)
    else:
        # Create empty table with schema
        # We write a dummy record then delete it to establish schema in older versions, 
        # or just pass empty list with schema. Let's do empty list.
        return db.create_table(table_name, schema=schema)

def save_lancedb(chunks: list[dict]):
    db = lancedb.connect(config.LANCE_DB_PATH)
    table_name = "chunks"
    
    if table_name in db.table_names():
        table = db.open_table(table_name)
        merge_builder = (
            table.merge_insert("id")
            .when_matched_update_all()
            .when_not_matched_insert_all()
        )
        merge_builder.execute(chunks)
    else:
        schema = pa.schema([
            pa.field("id", pa.string()),
            pa.field("text", pa.string()),
            pa.field("vector", pa.list_(pa.float32(), config.RAG_EMBED_DIM)),
            pa.field("source", pa.string()),
            pa.field("file_type", pa.string()),
            pa.field("char_start", pa.int32()),
            pa.field("char_end", pa.int32()),
            pa.field("chunk_index", pa.int32())
        ])
        db.create_table(table_name, data=chunks, schema=schema)

def save_qdrant(chunks: list[dict]):
    client = QdrantClient(path=str(config.QDRANT_DB_PATH))
    collection_name = "chunks"
    
    if not client.collection_exists(collection_name):
        client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(size=config.RAG_EMBED_DIM, distance=Distance.COSINE)
        )
        
    points = []
    for c in chunks:
        pt_id = str(uuid.UUID(c["id"]))
        points.append(PointStruct(
            id=pt_id,
            vector=c["vector"],
            payload={
                "id": c["id"],
                "text": c["text"],
                "source": c["source"],
                "file_type": c["file_type"],
                "char_start": c["char_start"],
                "char_end": c["char_end"],
                "chunk_index": c["chunk_index"]
            }
        ))
    client.upsert(collection_name=collection_name, points=points)

def save_faiss(chunks: list[dict]):
    faiss_dir = config.FAISS_DB_PATH
    os.makedirs(faiss_dir, exist_ok=True)
    index_path = faiss_dir / "index.faiss"
    meta_path = faiss_dir / "metadata.json"
    
    if index_path.exists() and meta_path.exists():
        index = faiss.read_index(str(index_path))
        with open(meta_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)
    else:
        index = faiss.IndexFlatIP(config.RAG_EMBED_DIM)
        metadata = {}
        
    new_vectors = []
    new_meta_list = []
    
    for c in chunks:
        c_id = c["id"]
        if c_id in metadata:
            continue
            
        vec_np = np.array(c["vector"], dtype=np.float32)
        norm = np.linalg.norm(vec_np)
        if norm > 0:
            vec_np = vec_np / norm
            
        new_vectors.append(vec_np)
        new_meta_list.append(c)
        
    if new_vectors:
        vecs_np = np.vstack(new_vectors).astype(np.float32)
        index.add(vecs_np)
        
        current_idx = index.ntotal - len(new_vectors)
        for offset, meta in enumerate(new_meta_list):
            metadata[meta["id"]] = {
                "faiss_idx": current_idx + offset,
                "text": meta["text"],
                "source": meta["source"],
                "file_type": meta["file_type"],
                "char_start": meta["char_start"],
                "char_end": meta["char_end"],
                "chunk_index": meta["chunk_index"]
            }
            
        faiss.write_index(index, str(index_path))
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)

# --- Queries ---

def query_lancedb(query_vector: list[float], k: int, filters: dict = None) -> list[dict]:
    db = lancedb.connect(config.LANCE_DB_PATH)
    if "chunks" not in db.table_names():
        return []
        
    table = db.open_table("chunks")
    query = table.search(query_vector).metric("cosine").limit(k)
    
    if filters:
        filter_parts = [f"{key} = '{val}'" for key, val in filters.items()]
        query = query.where(" AND ".join(filter_parts))
        
    results = query.to_list()
    
    formatted = []
    for r in results:
        score = 1.0 - r.get("_distance", 0.0)
        formatted.append({
            "id": r["id"],
            "text": r["text"],
            "source": r["source"],
            "file_type": r["file_type"],
            "char_start": r["char_start"],
            "char_end": r["char_end"],
            "chunk_index": r["chunk_index"],
            "score": float(score)
        })
    return formatted

def query_qdrant(query_vector: list[float], k: int, filters: dict = None) -> list[dict]:
    client = QdrantClient(path=str(config.QDRANT_DB_PATH))
    collection_name = "chunks"
    
    if not client.collection_exists(collection_name):
        return []
        
    qdrant_filter = None
    if filters:
        conditions = [FieldCondition(key=key, match=MatchValue(value=val)) for key, val in filters.items()]
        qdrant_filter = Filter(must=conditions)
        
    response = client.query_points(
        collection_name=collection_name,
        query=query_vector,
        query_filter=qdrant_filter,
        limit=k
    )
    
    formatted = []
    for r in response.points:
        payload = r.payload
        formatted.append({
            "id": payload["id"],
            "text": payload["text"],
            "source": payload["source"],
            "file_type": payload["file_type"],
            "char_start": payload["char_start"],
            "char_end": payload["char_end"],
            "chunk_index": payload["chunk_index"],
            "score": float(r.score)
        })
    return formatted

def query_faiss(query_vector: list[float], k: int, filters: dict = None) -> list[dict]:
    faiss_dir = config.FAISS_DB_PATH
    index_path = faiss_dir / "index.faiss"
    meta_path = faiss_dir / "metadata.json"
    
    if not index_path.exists() or not meta_path.exists():
        return []
        
    index = faiss.read_index(str(index_path))
    with open(meta_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)
        
    q_vec = np.array(query_vector, dtype=np.float32).reshape(1, -1)
    norm = np.linalg.norm(q_vec)
    if norm > 0:
        q_vec = q_vec / norm
        
    search_k = index.ntotal if filters else k
    distances, indices = index.search(q_vec, search_k)
    
    distances = distances[0]
    indices = indices[0]
    
    idx_to_meta = {v["faiss_idx"]: v for v in metadata.values()}
    
    formatted = []
    for dist, idx in zip(distances, indices):
        if idx == -1:
            continue
            
        meta = idx_to_meta.get(idx)
        if not meta:
            continue
            
        if filters:
            match = True
            for f_key, f_val in filters.items():
                if meta.get(f_key) != f_val:
                    match = False
                    break
            if not match:
                continue
                
        formatted.append({
            "id": [key for key, v in metadata.items() if v["faiss_idx"] == idx][0],
            "text": meta["text"],
            "source": meta["source"],
            "file_type": meta["file_type"],
            "char_start": meta["char_start"],
            "char_end": meta["char_end"],
            "chunk_index": meta["chunk_index"],
            "score": float(dist)
        })
        
        if len(formatted) >= k:
            break
            
    return formatted
