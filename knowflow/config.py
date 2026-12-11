"""Settings for KnowFlow. Secrets come from environment variables / a .env file, never from code."""
from __future__ import annotations

import os
from pathlib import Path

try:                                    # optional: read a local .env file if python-dotenv is installed
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
except ImportError:
    pass

ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = ROOT / "docs"                    # put your .md / .txt / .pdf files here
VECTOR_DIR = ROOT / "vectorstore"           # ChromaDB writes its files here
EVAL_FILE = ROOT / "eval" / "questions.json"
REPORTS_DIR = ROOT / "reports"

SUPPORTED_EXTENSIONS = {".md", ".txt", ".pdf"}

# ---- chunking
CHUNK_SIZE = 800          # characters per chunk (~150-200 words)
CHUNK_OVERLAP = 120       # characters shared by neighbouring chunks

# ---- retrieval
TOP_K = 4

# ---- models
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
GEMINI_CHAT_MODEL = os.getenv("GEMINI_CHAT_MODEL", "gemini-3.5-flash")
GEMINI_EMBED_MODEL = os.getenv("GEMINI_EMBED_MODEL", "models/gemini-embedding-001")

# "auto" = Gemini if an API key is set, otherwise the offline local mode
PROVIDER = os.getenv("KNOWFLOW_PROVIDER", "auto").lower()


def use_gemini() -> bool:
    if PROVIDER == "gemini":
        if not GOOGLE_API_KEY:
            raise RuntimeError("KNOWFLOW_PROVIDER=gemini but GOOGLE_API_KEY is not set")
        return True
    if PROVIDER == "local":
        return False
    return bool(GOOGLE_API_KEY)


def collection_name() -> str:
    # Different embedding models produce incompatible vectors -> separate collections
    return "knowflow_gemini" if use_gemini() else "knowflow_local"
