from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest

from ingest import DocumentPage, chunk_documents, load_documents
from rag import (
    ChromaVectorStore,
    RetrievedChunk,
    SentenceTransformerEmbedder,
    build_grounded_prompt,
    generate_grounded_answer,
    generate_without_rag,
)


class KeywordEmbedder:
    """Small deterministic stand-in for the local model in storage tests."""

    def embed(self, texts):
        vectors = []
        for text in texts:
            normalized = text.lower()
            vectors.append(
                [
                    float("orchid" in normalized or "staging" in normalized),
                    float("retrieval" in normalized or "embedding" in normalized),
                    0.1,
                ]
            )
        return vectors


def test_load_text_and_markdown_and_skip_empty(tmp_path: Path):
    (tmp_path / "notes.txt").write_text("  hello   world \n", encoding="utf-8")
    (tmp_path / "empty.md").write_text(" \n ", encoding="utf-8")
    nested = tmp_path / "nested"
    nested.mkdir()
    (nested / "more.md").write_text("Nested notes", encoding="utf-8")
    (tmp_path / "ignored.csv").write_text("not supported", encoding="utf-8")

    pages, errors = load_documents(tmp_path)

    assert [(page.source, page.text) for page in pages] == [
        ("nested/more.md", "Nested notes"),
        ("notes.txt", "hello world"),
    ]
    assert all(len(page.source_hash) == 64 for page in pages)
    assert errors == ["Skipped empty document: empty.md"]


def test_corrupt_pdf_reports_source_filename(tmp_path: Path):
    (tmp_path / "broken.pdf").write_bytes(b"not a valid PDF")

    pages, errors = load_documents(tmp_path)

    assert pages == []
    assert len(errors) == 1
    assert "broken.pdf" in errors[0]
    assert "invalid or unreadable PDF" in errors[0]


def test_chunking_respects_size_and_overlap():
    text = " ".join(f"word{i}" for i in range(120))
    page = DocumentPage("long.txt", None, text, hashlib.sha256(text.encode()).hexdigest())

    chunks = chunk_documents([page], chunk_size=30, overlap=5)

    assert len(chunks) > 1
    token_sets = [chunk.text.split() for chunk in chunks]
    assert all(len(tokens) <= 30 for tokens in token_sets)
    assert token_sets[0][-5:] == token_sets[1][:5]
    assert all(chunk.source == "long.txt" for chunk in chunks)


def test_sentence_transformer_embedder_wraps_model():
    class FakeModel:
        def encode(self, texts, **kwargs):
            assert texts == ["question"]
            assert kwargs["normalize_embeddings"] is True
            return np.array([[0.6, 0.8]], dtype=np.float32)

    embedding = SentenceTransformerEmbedder(model=FakeModel()).embed(["question"])
    np.testing.assert_allclose(embedding, [[0.6, 0.8]])
    assert type(embedding[0][0]) is float


def test_chroma_persistence_deduplication_and_relevant_retrieval(tmp_path: Path):
    embedder = KeywordEmbedder()
    store = ChromaVectorStore(tmp_path / "chroma", embedder=embedder)
    first_text = "The Orchid Relay staging value is orchid-stage-17."
    other_text = "Retrieval embeddings represent semantic meaning."
    pages = [
        DocumentPage("workflow.md", 2, first_text, "hash-workflow"),
        DocumentPage("retrieval.md", 1, other_text, "hash-retrieval"),
    ]
    chunks = chunk_documents(pages, chunk_size=100, overlap=10)

    assert store.add_documents(chunks) == 2
    assert store.add_documents(chunks) == 0
    assert store.count == 2
    matches = store.retrieve("What is the orchid staging value?", top_k=1)
    assert matches[0].source == "workflow.md"
    assert matches[0].page_number == 2
    assert matches[0].similarity > 0.9

    reopened = ChromaVectorStore(tmp_path / "chroma", embedder=embedder)
    assert reopened.count == 2
    assert reopened.retrieve("What is the orchid staging value?", top_k=1)[0].text == first_text


def test_empty_question_and_empty_database_handling(tmp_path: Path):
    store = ChromaVectorStore(tmp_path / "empty", embedder=KeywordEmbedder())
    assert store.retrieve("a valid question") == []
    with pytest.raises(ValueError, match="Enter a question"):
        store.retrieve(" ")
    with pytest.raises(ValueError, match="at least 1"):
        store.retrieve("question", top_k=0)


def test_grounded_prompt_includes_context_citations_and_fallback():
    chunk = RetrievedChunk(
        text="The staging label is orchid-stage-17.",
        source="workflow.md",
        page_number=2,
        similarity=0.91,
        chunk_id="chunk-1",
    )

    prompt = build_grounded_prompt("What is the staging label?", [chunk])

    assert "workflow.md, page 2" in prompt
    assert "orchid-stage-17" in prompt
    assert "using only the document excerpts" in prompt
    assert "I could not find the answer in the provided documents." in prompt


def test_missing_api_key_is_reported(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY is missing"):
        generate_without_rag("What is RAG?")


def test_empty_grounded_context_does_not_call_api():
    def should_not_be_called(*args, **kwargs):
        raise AssertionError("The API must not be called without retrieved context.")

    chunkless_answer = generate_grounded_answer(
        "What is unknown?", [], client=should_not_be_called
    )
    assert chunkless_answer == "I could not find the answer in the provided documents."


def test_generation_uses_grounded_context_and_direct_question():
    class FakeModels:
        def __init__(self):
            self.calls = []

        def generate_content(self, **kwargs):
            self.calls.append(kwargs)
            return type("Response", (), {"text": "Observed answer"})()

    class FakeClient:
        def __init__(self):
            self.models = FakeModels()

    client = FakeClient()
    chunk = RetrievedChunk(
        text="The staging label is orchid-stage-17.",
        source="workflow.md",
        page_number=2,
        similarity=0.91,
        chunk_id="chunk-1",
    )

    assert generate_grounded_answer("What is the label?", [chunk], client) == "Observed answer"
    assert "orchid-stage-17" in client.models.calls[0]["contents"]
    assert generate_without_rag("What is the label?", client) == "Observed answer"
    assert client.models.calls[1]["contents"] == "What is the label?"
