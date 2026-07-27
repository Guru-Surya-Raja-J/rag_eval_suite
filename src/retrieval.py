from pathlib import Path
import sys
# Add project root to sys.path
sys.path.append(str(Path(__file__).resolve().parent.parent))

import config
import src.openai_client as openai_client
import src.vector_store as vector_store

def retrieve_chunks(query: str, k: int = 3, filters: dict = None, db_type: str = None) -> list[dict]:
    """Retrieve top-k chunks for a query from the configured or specified database."""
    if db_type is None:
        db_type = config.RAG_DB_TYPE
        
    query_vector = openai_client.get_embedding(query)
    
    if db_type == "lancedb":
        return vector_store.query_lancedb(query_vector, k, filters)
    elif db_type == "qdrant":
        return vector_store.query_qdrant(query_vector, k, filters)
    elif db_type == "faiss":
        return vector_store.query_faiss(query_vector, k, filters)
    else:
        raise ValueError(f"Unknown database type: {db_type}")
