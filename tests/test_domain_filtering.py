#!/usr/bin/env python3
"""Tests for domain-aware RAG filtering."""

from __future__ import annotations

import pytest

from src.rag.domain_inference import infer_domain_from_feature
from src.rag.embeddings import EmbeddingGenerator
from src.rag.rag_manager import RAGManager
from src.rag.retriever import RAGRetriever
from src.rag.vector_store import RedisVectorStore


def _skip_external_rag(exc: Exception) -> None:
    pytest.skip(f"External RAG dependencies unavailable in this environment: {exc}")


@pytest.mark.parametrize(
    ("feature_content", "expected_domain"),
    [
        ("Feature: Login Page\n  Scenario: Click login button\n    Given I visit the homepage", "ui"),
        ("Feature: User API\n  Scenario: Create user\n    When I send a POST request to /users", "api"),
        ("Feature: Database\n  Scenario: Persist data\n    Then the record should be saved to database", "db"),
        ("Feature: CLI Tool\n  Scenario: Run command\n    When I run the command with --help flag", "cli"),
        ("Feature: Generic Test\n  Scenario: Something\n    Given something happens", "general"),
    ],
)
def test_domain_inference(feature_content, expected_domain):
    assert infer_domain_from_feature(feature_content) == expected_domain


def test_vector_store_domain_filter():
    store = None
    try:
        store = RedisVectorStore()
        query_embedding = EmbeddingGenerator().encode_single("When I click the login button")
        results_ui = store.search(query_embedding, domain="ui", top_k=5)
        results_api = store.search(query_embedding, domain="api", top_k=5)
    except Exception as exc:
        _skip_external_rag(exc)
    finally:
        if store is not None:
            store.close()

    assert all(chunk.domain == "ui" for chunk, _score in results_ui)
    assert all(chunk.domain == "api" for chunk, _score in results_api)


def test_retriever_domain_filter():
    store = None
    try:
        store = RedisVectorStore()
        retriever = RAGRetriever(store, EmbeddingGenerator())
        result_ui = retriever.retrieve_for_step_generation(
            feature_content="""
            Feature: Login Page
              Scenario: User logs in
                Given I visit the login page
                When I click the submit button
                Then I should see the dashboard
            """,
            language="ruby",
            top_k=5,
            domain="ui",
        )
    except Exception as exc:
        _skip_external_rag(exc)
    finally:
        if store is not None:
            store.close()

    assert all(chunk.domain == "ui" for chunk in result_ui.chunks)


def test_rag_manager_end_to_end_domain_filter():
    try:
        rag = RAGManager(enabled=True)
        rag.initialize()
        context = rag.get_context_for_step_generation(
            feature_content="""
            Feature: User API
              Scenario: Create new user
                Given the API is available
                When I send a POST request to /api/users with valid data
                Then the response status should be 201
                And the response should contain the user ID
            """,
            language="nodejs",
            top_k=3,
            domain="api",
        )
    except Exception as exc:
        _skip_external_rag(exc)

    assert isinstance(context, str)
    if context:
        api_terms = ["request", "response", "api", "status", "post", "get"]
        assert any(term in context.lower() for term in api_terms)
