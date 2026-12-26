"""Streamlit interface for document-grounded question answering."""

from __future__ import annotations

import streamlit as st

from config import CHROMA_DIR, DEFAULT_TOP_K, EMBEDDING_MODEL, GEMINI_MODEL
from ingest import ingest_documents
from rag import ChromaVectorStore, answer_with_rag, generate_without_rag


st.set_page_config(page_title="RAG Document Q&A", page_icon="📚", layout="wide")


@st.cache_resource
def get_services() -> ChromaVectorStore:
    return ChromaVectorStore()


def show_sources(chunks: list) -> None:
    if not chunks:
        st.info("No document chunks were retrieved.")
        return
    with st.expander(f"Retrieved context ({len(chunks)} chunks)", expanded=False):
        for index, chunk in enumerate(chunks, start=1):
            page = chunk.page_number if chunk.page_number is not None else "N/A"
            st.markdown(
                f"**{index}. {chunk.source} · page {page} · "
                f"similarity {chunk.similarity:.3f}**"
            )
            st.write(chunk.text)


st.title("📚 RAG Document Question Answering")
st.caption(
    "Ask questions about your own PDF, text, and Markdown documents. "
    "Answers with RAG use retrieved passages; the direct answer does not."
)

with st.sidebar:
    st.subheader("System status")
    try:
        store = get_services()
        st.success("Vector database ready" if store.count else "Ready · index is empty")
        st.metric("Indexed chunks", store.count)
    except (RuntimeError, ValueError, OSError) as exc:
        st.error(f"Could not initialize the local index: {exc}")
        store = None

    st.markdown(f"**Embedding model:** `{EMBEDDING_MODEL}`")
    st.markdown(f"**Vector database:** ChromaDB (`{CHROMA_DIR.name}`)")
    st.markdown(f"**Answer model:** `{GEMINI_MODEL}`")
    if st.button("Refresh index status", use_container_width=True):
        get_services.clear()
        st.rerun()
    if st.button("Rebuild document index", type="secondary", use_container_width=True):
        with st.spinner("Rebuilding the local document index..."):
            try:
                get_services.clear()
                _, _, warnings = ingest_documents(rebuild=True)
                for warning in warnings:
                    st.warning(warning)
                get_services.clear()
                st.success("Index rebuilt.")
                st.rerun()
            except (RuntimeError, ValueError, OSError) as exc:
                st.error(f"Index rebuild failed: {exc}")

question = st.text_input(
    "Your question",
    placeholder="Example: What is the unique staging label used by the demo workflow?",
)
rag_column, direct_column, compare_column = st.columns(3)

if "last_result" not in st.session_state:
    st.session_state.last_result = None

with rag_column:
    ask_rag = st.button("Ask with RAG", type="primary", use_container_width=True)
with direct_column:
    ask_direct = st.button("Ask without RAG", use_container_width=True)
with compare_column:
    compare = st.button("Compare Both", use_container_width=True)

if ask_rag or ask_direct or compare:
    if not question.strip():
        st.error("Enter a question before submitting.")
    elif store is None:
        st.error("The local vector database could not be initialized.")
    else:
        try:
            if ask_rag:
                with st.spinner("Retrieving relevant passages and asking Gemini..."):
                    rag_answer, chunks = answer_with_rag(question, store, DEFAULT_TOP_K)
                st.session_state.last_result = {
                    "mode": "rag",
                    "rag_answer": rag_answer,
                    "chunks": chunks,
                }
            elif ask_direct:
                with st.spinner("Asking Gemini without document retrieval..."):
                    direct_answer = generate_without_rag(question)
                st.session_state.last_result = {
                    "mode": "direct",
                    "direct_answer": direct_answer,
                    "chunks": [],
                }
            else:
                with st.spinner("Running both answers for the same question..."):
                    rag_answer, chunks = answer_with_rag(question, store, DEFAULT_TOP_K)
                    direct_answer = generate_without_rag(question)
                st.session_state.last_result = {
                    "mode": "compare",
                    "rag_answer": rag_answer,
                    "direct_answer": direct_answer,
                    "chunks": chunks,
                }
        except (RuntimeError, ValueError, OSError) as exc:
            st.error(f"Could not complete the request: {exc}")

result = st.session_state.last_result
if result:
    mode = result["mode"]
    if mode == "compare":
        left, right = st.columns(2)
        with left:
            st.subheader("With RAG")
            st.markdown(result["rag_answer"])
        with right:
            st.subheader("Without RAG")
            st.markdown(result["direct_answer"])
        st.caption(
            "The RAG answer can use the retrieved project documents and cite them. "
            "The direct answer receives only the question, so it cannot know private "
            "or fictional facts found only in this collection."
        )
    elif mode == "rag":
        st.subheader("Answer with RAG")
        st.markdown(result["rag_answer"])
    else:
        st.subheader("Answer without RAG")
        st.markdown(result["direct_answer"])
    show_sources(result["chunks"])
