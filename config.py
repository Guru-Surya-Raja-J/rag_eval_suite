import os
from pathlib import Path
from dotenv import load_dotenv

# Load env variables from .env file at root
PROJECT_DIR = Path(__file__).resolve().parent
load_dotenv(PROJECT_DIR / ".env")

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
RAG_DB_TYPE = os.getenv("RAG_DB_TYPE", "lancedb").lower()

LANCE_DB_PATH = PROJECT_DIR / "data" / "lancedb"
QDRANT_DB_PATH = PROJECT_DIR / "data" / "qdrant"
FAISS_DB_PATH = PROJECT_DIR / "data" / "faiss"

# Ensure data directory exists
os.makedirs(PROJECT_DIR / "data", exist_ok=True)

RAG_EMBED_MODEL = os.getenv("RAG_EMBED_MODEL", "text-embedding-3-small")
try:
    RAG_EMBED_DIM = int(os.getenv("RAG_EMBED_DIM", "1536"))
except ValueError:
    RAG_EMBED_DIM = 1536

RAG_GEN_MODEL = os.getenv("RAG_GEN_MODEL", "gpt-4o-mini")
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "gpt-4o")

HOST = os.getenv("HOST", "127.0.0.1")
try:
    PORT = int(os.getenv("PORT", "8000"))
except ValueError:
    PORT = 8000

# Determine if we should run in mock mode
# Mock mode is active if OPENAI_API_KEY is empty, "mock", or contains placeholder text
IS_MOCK = (
    not OPENAI_API_KEY
    or OPENAI_API_KEY.lower().strip() in ["", "mock", "dummy", "your-openai-key-here"]
    or "your-" in OPENAI_API_KEY.lower()
)

if IS_MOCK:
    print("[WARNING] Running in MOCK MODE because no valid OPENAI_API_KEY was found in environment or .env file.")
else:
    print("[INFO] Running in ACTIVE LLM MODE using OpenAI API.")
