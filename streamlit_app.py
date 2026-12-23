"""
Streamlit Chatbot UI for the Intelligent Complaint Analysis RAG Pipeline.

Run locally with:
    streamlit run streamlit_app.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Dict, List

import streamlit as st

# Add project root to Python import path so `src.*` resolves cleanly
PROJECT_ROOT = Path(__file__).parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Configure Hugging Face cache before importing/loading models
from src.config import setup_hf_cache

setup_hf_cache()

from src import config
from src.llm import format_docs_for_context
from src.rag_pipeline import RAGPipeline

# Keep prompt context within FLAN-T5's comfortable input length
MAX_CONTEXT_CHARS = 1500


@st.cache_resource(show_spinner="Loading FAISS index, embedding model, and FLAN-T5...")
def load_rag_pipeline() -> RAGPipeline:
    """Load and cache the RAG pipeline once across all Streamlit sessions."""
    return RAGPipeline(
        retrieval_k=config.RETRIEVAL_K,
        max_context_chars=MAX_CONTEXT_CHARS,
    )


def update_retriever_k(rag: RAGPipeline, k: int) -> None:
    """Update the retriever's top-k setting when the sidebar slider changes."""
    if rag.retrieval_k != k:
        rag.retrieval_k = k
        rag.retriever = rag.vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": k},
        )


def stream_words(text: str, delay: float = 0.04):
    """Yield words with a short delay to simulate token-by-token streaming."""
    for word in text.split():
        yield word + " "
        time.sleep(delay)


def serialize_sources(docs) -> List[Dict[str, str]]:
    """Convert retrieved LangChain Document objects into serializable dicts."""
    serialized = []
    for doc in docs:
        meta = doc.metadata or {}
        content = doc.page_content.replace("\n", " ").strip()
        if len(content) > 300:
            content = content[:300] + "..."
        serialized.append(
            {
                "complaint_id": str(meta.get("complaint_id", "N/A")),
                "product": str(meta.get("product", "N/A")),
                "chunk_index": str(meta.get("chunk_index", "N/A")),
                "content": content,
            }
        )
    return serialized


def render_sources(sources: List[Dict[str, str]], expanded: bool = False) -> None:
    """Render retrieved source chunks in a clean expander."""
    if not sources:
        return

    with st.expander(f"📚 Sources Used ({len(sources)})", expanded=expanded):
        for i, src in enumerate(sources, start=1):
            st.markdown(
                f"**Source {i}** — "
                f"`complaint_id`: {src['complaint_id']} | "
                f"`product`: {src['product']} | "
                f"`chunk_index`: {src['chunk_index']}"
            )
            st.info(src["content"])


def main() -> None:
    """Render the Streamlit RAG chatbot interface."""
    st.set_page_config(
        page_title="Financial Services RAG Chatbot",
        page_icon="🏦",
        layout="centered",
    )

    st.title("🏦 Intelligent Complaint Analysis Chatbot")
    st.caption(
        "Ask questions about financial service complaints and get AI-powered answers with source citations."
    )

    # Sidebar controls
    with st.sidebar:
        st.header("⚙️ Settings")
        k = st.slider(
            "Number of Sources (k)",
            min_value=1,
            max_value=10,
            value=config.RETRIEVAL_K,
            step=1,
            help="How many document chunks to retrieve from FAISS.",
        )
        enable_streaming = st.toggle(
            "Enable Streaming",
            value=True,
            help="Show response word-by-word.",
        )

        if st.button("🗑️ Clear Conversation", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

        st.divider()
        with st.expander("ℹ️ About this Chatbot", expanded=False):
            st.markdown(
                """
                **How it works:**
                1. Your question is converted into a vector embedding (`all-MiniLM-L6-v2`).
                2. FAISS searches complaint chunks for the top-`k` matches.
                3. `FLAN-T5` generates an answer grounded in the retrieved context.
                4. Source chunks are shown below each answer for verification.
                """
            )
        st.caption(
            f"Models: `{config.EMBEDDING_MODEL_NAME}` & `{config.LLM_MODEL_NAME}`"
        )

    # Load RAG pipeline
    try:
        rag = load_rag_pipeline()
    except FileNotFoundError as exc:
        st.error(
            "**Vector store not found!**\n\n"
            "Please preprocess the data and build the FAISS index first:\n"
            "1. Run `notebook/eda_and_preprocessing.ipynb`\n"
            "2. Run `python -m src.chunk_embed_index`\n\n"
            f"Details: `{exc}`"
        )
        st.stop()
    except Exception as exc:
        st.error(f"Error loading RAG pipeline: {exc}")
        st.stop()

    # Initialize chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Render previous messages
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and msg.get("sources"):
                render_sources(msg["sources"], expanded=False)

    # Handle new user input
    prompt = st.chat_input(
        "Type your question here... (e.g., 'What are common issues with credit cards?')"
    )
    if not prompt or not prompt.strip():
        return

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        try:
            update_retriever_k(rag, k)
            with st.spinner("Searching complaints and generating answer..."):
                docs = rag.retrieve(prompt)
                formatted_context = format_docs_for_context(
                    docs, max_chars=MAX_CONTEXT_CHARS
                )
                answer = rag.generate(prompt, formatted_context)
                sources = serialize_sources(docs)

            if enable_streaming and answer:
                st.write_stream(stream_words(answer))
            else:
                st.markdown(answer)

            render_sources(sources, expanded=True)

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": answer,
                    "sources": sources,
                }
            )
        except Exception as exc:
            error_msg = f"Error generating answer: {exc}"
            st.error(error_msg)
            st.session_state.messages.append(
                {"role": "assistant", "content": error_msg, "sources": []}
            )


if __name__ == "__main__":
    main()
