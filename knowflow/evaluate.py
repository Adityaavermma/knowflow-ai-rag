"""Measure retrieval quality with Hit@k and MRR.

    python -m knowflow.evaluate

eval/questions.json holds questions with the document (and a key phrase) that
contains the answer. For each question we retrieve the top 5 chunks and ask:

  * doc-level Hit@k   - is a chunk from the right DOCUMENT in the top k?
  * chunk-level Hit@k - is a chunk that actually CONTAINS the key phrase in the top k? (stricter)
  * MRR               - mean of 1/rank of the first correct chunk (1.0 = always first)

We evaluate RETRIEVAL separately from the LLM on purpose: if the right chunk is
not retrieved, no LLM can answer correctly, so retrieval is the first thing to measure.
"""
from __future__ import annotations

import json

from . import config
from .rag import KnowFlowRAG, Source


def is_doc_hit(s: Source, item: dict) -> bool:
    return s.source == item["expected_source"]


def is_chunk_hit(s: Source, item: dict) -> bool:
    return is_doc_hit(s, item) and item["must_contain"].lower() in s.text.lower()


def hit_at_k(results: list[list[Source]], items: list[dict], k: int, rule) -> float:
    hits = [any(rule(s, item) for s in res[:k]) for res, item in zip(results, items)]
    return sum(hits) / len(hits)


def mrr(results: list[list[Source]], items: list[dict], rule) -> float:
    total = 0.0
    for res, item in zip(results, items):
        for rank, s in enumerate(res, start=1):
            if rule(s, item):
                total += 1 / rank
                break
    return total / len(items)


def run(max_k: int = 5) -> dict:
    items = json.loads(config.EVAL_FILE.read_text(encoding="utf-8"))
    rag = KnowFlowRAG()
    results = [rag.retrieve(item["question"], k=max_k) for item in items]

    report = {"mode": rag.mode, "collection": config.collection_name(), "n_questions": len(items)}
    for level, rule in (("doc", is_doc_hit), ("chunk", is_chunk_hit)):
        for k in (1, 3, 5):
            report[f"{level}_hit@{k}"] = round(hit_at_k(results, items, k, rule), 3)
        report[f"{level}_mrr"] = round(mrr(results, items, rule), 3)

    print(f"Retrieval evaluation - {rag.mode} - {len(items)} questions\n")
    print(f"{'':<8}{'Hit@1':>8}{'Hit@3':>8}{'Hit@5':>8}{'MRR':>8}")
    for level in ("doc", "chunk"):
        print(f"{level:<8}" + "".join(f"{report[f'{level}_hit@{k}']:>8.2f}" for k in (1, 3, 5))
              + f"{report[f'{level}_mrr']:>8.2f}")

    misses = []
    for res, item in zip(results, items):
        if not any(is_chunk_hit(s, item) for s in res[:3]):
            misses.append({"question": item["question"], "expected": item["expected_source"],
                           "got": [s.source for s in res[:3]]})
    if misses:
        print("\nQuestions without a correct chunk in the top 3:")
        for m in misses:
            print(f"  - {m['question']}\n      expected {m['expected']}, got {m['got']}")
    report["misses_top3"] = misses

    config.REPORTS_DIR.mkdir(exist_ok=True)
    out = config.REPORTS_DIR / f"retrieval_eval_{config.collection_name()}.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out}")
    return report


if __name__ == "__main__":
    run()
