"""CI Quality Gate for Hybrid RAG Compliance Policy Retrieval (Lexical vs. Vector vs. Hybrid RRF)."""

from __future__ import annotations

from src.rag_eval import run_rag_eval


def test_hybrid_rag_retrieval_meets_ci_gates() -> None:
    report = run_rag_eval()
    hyb = report["hybrid_rrf"]
    vec = report["vector_only"]
    lex = report["lexical_only"]

    assert hyb["recall_at_3"] >= 0.90, f"Hybrid Recall@3 regressed: {hyb['recall_at_3']}"
    assert hyb["recall_at_5"] >= 0.95, f"Hybrid Recall@5 regressed: {hyb['recall_at_5']}"
    assert hyb["mrr"] >= vec["mrr"], f"Hybrid MRR ({hyb['mrr']}) should match or beat vector-only ({vec['mrr']})"
    assert hyb["mrr"] >= lex["mrr"], f"Hybrid MRR ({hyb['mrr']}) should match or beat lexical-only ({lex['mrr']})"
