"""Parse files into LangChain `Document` objects (text + metadata)."""
from __future__ import annotations

import hashlib
from pathlib import Path

from langchain_core.documents import Document

from . import config


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_file(path: Path) -> list[Document]:
    """One Document per file for text/markdown, one per PAGE for PDFs (so citations can say p. 3)."""
    suffix = path.suffix.lower()
    if suffix in {".md", ".txt"}:
        text = path.read_text(encoding="utf-8", errors="replace")
        return [Document(page_content=text, metadata={"source": path.name, "page": 1})]
    if suffix == ".pdf":
        from pypdf import PdfReader                     # imported only when a PDF shows up
        reader = PdfReader(str(path))
        docs = []
        for i, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:                                    # scanned pages have no text layer
                docs.append(Document(page_content=text, metadata={"source": path.name, "page": i}))
        return docs
    raise ValueError(f"Unsupported file type: {path.name}")


def list_document_files(folder: Path = config.DOCS_DIR) -> list[Path]:
    return sorted(p for p in folder.iterdir()
                  if p.is_file() and p.suffix.lower() in config.SUPPORTED_EXTENSIONS)
