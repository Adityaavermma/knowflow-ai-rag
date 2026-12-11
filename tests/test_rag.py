"""Run from the project folder with:  python -m pytest -q
These tests force the offline mode, so they need no API key and no internet."""
from __future__ import annotations

import os

os.environ["KNOWFLOW_PROVIDER"] = "local"        # must be set before importing knowflow

import math  # noqa: E402

import pytest  # noqa: E402
from langchain_core.documents import Document  # noqa: E402

from knowflow import config  # noqa: E402
from knowflow.embeddings import LocalHashEmbeddings  # noqa: E402
from knowflow.evaluate import hit_at_k, is_doc_hit, mrr  # noqa: E402
from knowflow.ingest import get_vectorstore, ingest, split_documents  # noqa: E402
from knowflow.rag import NOT_FOUND, KnowFlowRAG, Source, extractive_answer  # noqa: E402


def test_hash_embeddings_are_deterministic_and_normalised():
    e = LocalHashEmbeddings()
    a, b = e.embed_query("annual leave days"), e.embed_query("annual leave days")
    assert a == b
    assert math.isclose(sum(v * v for v in a), 1.0, rel_tol=1e-9)


def test_similar_texts_are_closer_than_unrelated_texts():
    e = LocalHashEmbeddings()
    q = e.embed_query("minimum password length")
    near = e.embed_query("Passwords must be at least 14 characters long")
    far = e.embed_query("The daily meal allowance for travel is 75 USD")
    dot = lambda x, y: sum(i * j for i, j in zip(x, y))  # noqa: E731
    assert dot(q, near) > dot(q, far)


def test_chunks_respect_size_and_get_metadata():
    text = "# Title\n\n" + ("This is a sentence about remote work. " * 120)
    chunks = split_documents([Document(page_content=text, metadata={"source": "x.md", "page": 1})])
    assert len(chunks) > 1
    assert all(len(c.page_content) <= config.CHUNK_SIZE for c in chunks)
    assert [c.metadata["chunk"] for c in chunks] == list(range(1, len(chunks) + 1))


@pytest.fixture()
def store(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "leave.md").write_text("# Leave\n\nEmployees receive 24 days of paid annual leave.",
                                   encoding="utf-8")
    (docs / "security.md").write_text("# Security\n\nPasswords must be at least 14 characters.",
                                      encoding="utf-8")
    return docs, tmp_path / "vs"


def test_ingest_is_incremental(store):
    docs, vs_dir = store
    first = ingest(docs, vs_dir, collection="test_incremental")
    assert sorted(first["added"]) == ["leave.md", "security.md"]
    second = ingest(docs, vs_dir, collection="test_incremental")
    assert sorted(second["skipped"]) == ["leave.md", "security.md"]
    (docs / "leave.md").write_text("# Leave\n\nEmployees receive 25 days now.", encoding="utf-8")
    (docs / "security.md").unlink()
    third = ingest(docs, vs_dir, collection="test_incremental")
    assert third["updated"] == ["leave.md"] and third["removed"] == ["security.md"]
    assert third["total_chunks_in_store"] == 1


def test_retrieval_and_cited_answer(store):
    docs, vs_dir = store
    ingest(docs, vs_dir, collection="test_answer")
    rag = KnowFlowRAG(k=2, vectorstore=get_vectorstore(vs_dir, "test_answer"))
    ans = rag.ask("How many days of annual leave do employees get?")
    assert ans.sources[0].source == "leave.md"
    assert "24 days" in ans.text and "[1]" in ans.text


def test_extractive_answer_says_not_found_when_nothing_matches():
    src = [Source(1, "a.md", 1, 1, "", 0.1, "Passwords must be at least 14 characters long.")]
    assert extractive_answer("Who won the world cup?", src) == NOT_FOUND


def test_hit_at_k_and_mrr():
    items = [{"expected_source": "a.md"}, {"expected_source": "b.md"}]
    mk = lambda name: Source(0, name, 1, 1, "", 0, "")  # noqa: E731
    results = [[mk("a.md"), mk("c.md")], [mk("c.md"), mk("b.md")]]
    assert hit_at_k(results, items, 1, is_doc_hit) == 0.5
    assert hit_at_k(results, items, 2, is_doc_hit) == 1.0
    assert mrr(results, items, is_doc_hit) == pytest.approx((1 + 0.5) / 2)
