import time
import logging
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from pathlib import Path
import sys

# Add project root to sys.path
sys.path.append(str(Path(__file__).resolve().parent.parent))

import config
import src.generator as generator
import src.openai_client as openai_client

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("rag_service.log", encoding="utf-8")
    ]
)
logger = logging.getLogger("rag_service")

app = FastAPI(
    title="Cost-Efficient RAG API Service",
    description="A lightweight, production-ready QA service backed by a low-cost embedded vector store.",
    version="1.0.0"
)

class QueryRequest(BaseModel):
    query: str = Field(..., description="The user query text.")
    k: int = Field(3, ge=1, le=10, description="Number of context chunks to retrieve.")
    filters: dict = Field(None, description="Metadata filtering dictionary.")
    db_type: str = Field(None, description="Database override (lancedb, qdrant, faiss).")

class Citation(BaseModel):
    source: str
    id: str

class ChunkResponse(BaseModel):
    id: str
    text: str
    source: str
    file_type: str
    score: float

class QueryResponse(BaseModel):
    query: str
    answer: str
    retrieved_chunks: list[ChunkResponse]
    citations: list[Citation]
    latency_ms: float
    token_usage: dict

@app.post("/query", response_model=QueryResponse)
async def query_endpoint(request: QueryRequest):
    start_time = time.perf_counter()
    
    try:
        # Reset token usage
        _ = openai_client.get_token_usage()
        
        result = generator.generate_rag_answer(
            query=request.query,
            k=request.k,
            filters=request.filters,
            db_type=request.db_type
        )
        
        usage = openai_client.get_token_usage()
        
        end_time = time.perf_counter()
        latency_ms = (end_time - start_time) * 1000
        
        logger.info(
            f"Query: '{request.query}' | "
            f"Database: '{request.db_type or config.RAG_DB_TYPE}' | "
            f"Latency: {latency_ms:.2f}ms | "
            f"Chunks: {len(result['retrieved_chunks'])} | "
            f"Tokens: Prompt={usage['prompt_tokens']}, Completion={usage['completion_tokens']}, Total={usage['total_tokens']}"
        )
        
        return QueryResponse(
            query=result["query"],
            answer=result["answer"],
            retrieved_chunks=result["retrieved_chunks"],
            citations=result["citations"],
            latency_ms=latency_ms,
            token_usage=usage
        )
        
    except Exception as e:
        logger.error(f"Error handling query request: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
async def health_endpoint():
    return {"status": "healthy", "database": config.RAG_DB_TYPE, "mock_mode": config.IS_MOCK}
