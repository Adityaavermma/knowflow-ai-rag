"""Ingestion pipeline:  files -> parse -> chunk -> embed -> ChromaDB.

    python -m knowflow.ingest            # incremental: only new / changed files
    python -m knowflow.ingest --reset    # wipe the collection and rebuild everything

Incremental ingestion: we store a SHA-256 fingerprint of every file in a
manifest. Unchanged files are skipped (no wasted embedding calls); changed
files have their old chunks deleted before the new ones are added; deleted
files have their chunks removed.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import chromadb
from chromadb.config import Settings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from . import config
from .embeddings import get_embeddings
from .loaders import file_sha256, list_document_files, load_file


def get_vectorstore(persist_dir: Path = config.VECTOR_DIR, collection: str | None = None) -> Chroma:
    persist_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(persist_dir),
                                       settings=Settings(anonymized_telemetry=False))
    return Chroma(
        client=client,
        collection_name=collection or config.collection_name(),
        embedding_function=get_embeddings(),
        collection_metadata={"hnsw:space": "cosine"},    # compare vectors by angle (cosine)
    )


def split_documents(docs: list[Document]) -> list[Document]:
    """Cut documents into overlapping chunks and give each one a stable id + position."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        separators=["\n## ", "\n### ", "\n\n", "\n", ". ", " ", ""],   # try big boundaries first
    )
    chunks = splitter.split_documents(docs)
    counters: dict[tuple, int] = {}
    for c in chunks:
        key = (c.metadata["source"], c.metadata.get("page", 1))
        counters[key] = counters.get(key, 0) + 1
        c.metadata["chunk"] = counters[key]
        c.metadata["section"] = nearest_heading(c.page_content)
    return chunks


def nearest_heading(text: str) -> str:
    for line in text.splitlines():
        if line.lstrip().startswith("#"):
            return line.lstrip("# ").strip()
    return ""


def chunk_id(c: Document) -> str:
    m = c.metadata
    return f"{m['source']}::p{m.get('page', 1)}::c{m['chunk']}"


def load_manifest(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def ingest(docs_dir: Path = config.DOCS_DIR, persist_dir: Path = config.VECTOR_DIR,
           reset: bool = False, collection: str | None = None) -> dict:
    vs = get_vectorstore(persist_dir, collection)
    manifest_path = persist_dir / f"manifest_{vs._collection.name}.json"
    if reset:
        vs.reset_collection()
        manifest = {}
    else:
        manifest = load_manifest(manifest_path)

    files = list_document_files(docs_dir)
    current = {f.name for f in files}
    summary = {"added": [], "updated": [], "skipped": [], "removed": [], "chunks_written": 0}

    # Files that disappeared from the folder -> delete their chunks
    for gone in sorted(set(manifest) - current):
        vs._collection.delete(where={"source": gone})
        manifest.pop(gone)
        summary["removed"].append(gone)

    for f in files:
        digest = file_sha256(f)
        if manifest.get(f.name) == digest:
            summary["skipped"].append(f.name)
            continue
        is_update = f.name in manifest
        vs._collection.delete(where={"source": f.name})          # drop stale chunks first
        chunks = split_documents(load_file(f))
        if chunks:
            vs.add_documents(chunks, ids=[chunk_id(c) for c in chunks])
        manifest[f.name] = digest
        summary["updated" if is_update else "added"].append(f.name)
        summary["chunks_written"] += len(chunks)
        print(f"  {'updated' if is_update else 'added  '} {f.name:<32} {len(chunks):>3} chunks")

    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    summary["total_chunks_in_store"] = vs._collection.count()
    summary["collection"] = vs._collection.name
    return summary


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Ingest documents into ChromaDB")
    p.add_argument("--reset", action="store_true", help="delete everything and rebuild")
    args = p.parse_args(argv)
    mode = "Gemini embeddings" if config.use_gemini() else "LOCAL offline embeddings (no API key found)"
    print(f"Ingesting {config.DOCS_DIR} using {mode}")
    s = ingest(reset=args.reset)
    print(f"Done. added={len(s['added'])} updated={len(s['updated'])} skipped={len(s['skipped'])} "
          f"removed={len(s['removed'])} | chunks in '{s['collection']}': {s['total_chunks_in_store']}")


if __name__ == "__main__":
    main()
