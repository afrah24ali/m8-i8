"""Learner-written tests for the RAG pipeline."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from rag_service import retrieve, build_prompt, groundedness_score


def test_retrieve_returns_k_or_fewer():
    """retrieve(query, k=N) should return at most N items, each a dict."""
    results = retrieve("What is semantic search?", k=5)

    assert isinstance(results, list)
    assert len(results) <= 5

    for item in results:
        assert isinstance(item, dict)
        assert "doc_id" in item
        assert "title" in item
        assert "answer_text" in item


def test_build_prompt_includes_context():
    """build_prompt(query, contexts) should include numbered context lines."""
    query = "What is Python?"

    contexts = [
        {
            "doc_id":"1",
            "title":"Python",
            "answer_text":"python is used for data analysis and machine learning.",
        },
        {
            "doc_id":"2",
            "title":"AI",
            "answer_text":"AI systems can learn patterns from data.",
        },
        {
            "doc_id":"3",
            "title":"Data Analysis",
            "answer_text":"Data analysis helps people understand information.",
        },
        {
            "doc_id":"4",
            "title":"Machine Learning",
            "answer_text":"Machine learning is a field of artificial intelligence.",
        },
        {
            "doc_id":"5",
            "title":"Programming",
            "answer_text":"Programming is used to build software systems.",
        },
    ]

    prompt = build_prompt(query, contexts)

    assert (
        'Answer the question using only the context. If the context does not contain the answer, say "I don\'t know."'
        in prompt
    )
    assert "Context:" in prompt
    assert "[1] Python: python is used for data analysis and machine learning." in prompt
    assert "[2] AI: AI systems can learn patterns from data." in prompt
    assert "[3] Data Analysis: Data analysis helps people understand information." in prompt
    assert "[4] Machine Learning: Machine learning is a field of artificial intelligence." in prompt
    assert "[5] Programming: Programming is used to build software systems." in prompt
    assert f"Question: {query}" in prompt
    assert prompt.strip().endswith("Answer:")


def test_groundedness_zero_for_unrelated_answer():
    """groundedness_score(unrelated_answer, contexts) should be ~ 0.0."""
    contexts = [
        {"answer_text": "the quick brown fox"},
        {"answer_text": "jumps over the lazy dog"},
    ]

    score = groundedness_score("xyzzy plugh quux", contexts)

    assert score <= 0.1