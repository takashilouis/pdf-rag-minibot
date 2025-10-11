import io
import re
import pickle
import hashlib
from pathlib import Path
from typing import Any, Dict, List, Tuple

import faiss
import numpy as np
import ollama
import streamlit as st
from pypdf import PdfReader

# -----------------------
# Page configuration
# -----------------------
st.set_page_config(page_title="PDF RAG Minibot", page_icon="📄", layout="wide")

# -----------------------
# Defaults / constants
# -----------------------
DEFAULT_GEN_MODEL = "llama3.1:8b"
DEFAULT_EMBED_MODEL = "nomic-embed-text"
DEFAULT_CHUNK_CHARS = 1200
DEFAULT_OVERLAP = 200
MAX_CTX_CHARS = 5000
RETRIEVE_TOP_K = 5

SYSTEM_PROMPT = (
    "You are a precise assistant. Use only the provided context. "
    "Cite sources as [file | page | chunk]. If unsure, say you are unsure."
)

# -----------------------
# Utility functions
# -----------------------

def normalize_whitespace(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip()


def split_text(text: str, chunk_chars: int, overlap: int) -> List[str]:
    text = normalize_whitespace(text)
    chunks: List[str] = []
    position = 0
    length = len(text)

    while position < length:
        end = min(length, position + chunk_chars)
        chunks.append(text[position:end])
        if end == length:
            break
        position = max(0, end - overlap)
    return chunks


def load_pdf_chunks_from_bytes(file_bytes: bytes, filename: str, chunk_chars: int, overlap: int) -> List[Tuple[str, Dict[str, Any]]]:
    output: List[Tuple[str, Dict[str, Any]]] = []
    reader = PdfReader(io.BytesIO(file_bytes))
    for page_index, page in enumerate(reader.pages, start=1):
        page_text = page.extract_text() or ""
        if not page_text.strip():
            continue
        for chunk_index, chunk in enumerate(split_text(page_text, chunk_chars, overlap)):
            meta = {
                "file": filename,
                "filetype": "pdf",
                "page": page_index,
                "chunk_in_page": chunk_index,
            }
            output.append((chunk, meta))
    return output


def embed_texts(texts: List[str], model: str) -> np.ndarray:
    vectors: List[List[float]] = []
    for text in texts:
        embedding_response = ollama.embeddings(model=model, prompt=text)
        vectors.append(embedding_response["embedding"])
    return np.array(vectors, dtype="float32")


def build_faiss_index(embeddings: np.ndarray) -> faiss.IndexFlatIP:
    faiss.normalize_L2(embeddings)
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    return index


def embed_query(query: str, model: str) -> np.ndarray:
    vec = ollama.embeddings(model=model, prompt=query)["embedding"]
    arr = np.array(vec, dtype="float32")[None, :]
    faiss.normalize_L2(arr)
    return arr


def format_source(meta: Dict[str, Any], chunk_id: int) -> str:
    file = meta.get("file")
    page = meta.get("page")
    if page:
        return f"[{file} | p.{page} | chunk {chunk_id}]"
    return f"[{file} | chunk {chunk_id}]"


def retrieve(index: faiss.IndexFlatIP, chunks: List[str], metas: List[Dict[str, Any]], query: str, k: int, embed_model: str) -> List[Tuple[str, Dict[str, Any], float, int]]:
    query_vec = embed_query(query, embed_model)
    sims, ids = index.search(query_vec, k)
    results: List[Tuple[str, Dict[str, Any], float, int]] = []
    for rank, idx in enumerate(ids[0]):
        if idx == -1:
            continue
        results.append((chunks[idx], metas[idx], float(sims[0][rank]), int(idx)))
    return results


def build_prompt(user_question: str, context: List[Tuple[str, Dict[str, Any], float, int]], chat_history: List[Dict[str, str]]) -> List[Dict[str, str]]:
    # Trim context to a budget
    budget = MAX_CTX_CHARS
    selected: List[Tuple[str, Dict[str, Any], float, int]] = []
    for text, meta, sim, cid in context:
        trimmed = text[: min(len(text), max(200, budget // max(1, len(context))))]
        selected.append((trimmed, meta, sim, cid))

    context_blocks: List[str] = []
    for text, meta, _sim, cid in selected:
        context_blocks.append(f"{format_source(meta, cid)}\n{text}")
    context_text = "\n\n".join(context_blocks)

    # Include recent conversation history (last 5 exchanges)
    messages: List[Dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    for m in chat_history[-10:]:
        messages.append(m)

    user_content = f"Question: {user_question}\n\nContext:\n{context_text}\n\nAnswer:"
    messages.append({"role": "user", "content": user_content})
    return messages


# -----------------------
# Sidebar controls
# -----------------------
st.sidebar.title("Settings")
embed_model = st.sidebar.text_input("Embedding model", value=DEFAULT_EMBED_MODEL)
gen_model = st.sidebar.text_input("Generation model", value=DEFAULT_GEN_MODEL)
chunk_chars = st.sidebar.number_input("Chunk size (chars)", min_value=200, max_value=4000, step=100, value=DEFAULT_CHUNK_CHARS)
overlap = st.sidebar.number_input("Overlap (chars)", min_value=0, max_value=1000, step=50, value=DEFAULT_OVERLAP)
k = st.sidebar.number_input("Top-K retrieval", min_value=1, max_value=20, step=1, value=RETRIEVE_TOP_K)

if st.sidebar.button("Reset session"):
    st.session_state.clear()
    st.rerun()

# -----------------------
# App header
# -----------------------
st.title("📄 PDF RAG Minibot")
st.caption("Upload PDFs, then chat with them locally using Ollama models.")

# -----------------------
# Session state bootstrap
# -----------------------
if "index" not in st.session_state:
    st.session_state.index = None
    st.session_state.chunks: List[str] = []
    st.session_state.metas: List[Dict[str, Any]] = []
    st.session_state.history: List[Dict[str, str]] = []  # chat history
    st.session_state.loaded_files: List[str] = []
    st.session_state.file_hashes: List[str] = []  # track file content hashes

# -----------------------
# File upload & indexing
# -----------------------
st.subheader("1) Upload PDF files")
uploaded_files = st.file_uploader("Upload one or more PDFs", type=["pdf"], accept_multiple_files=True)

if uploaded_files:
    # Check if files have changed by comparing hashes
    current_hashes = []
    for uf in uploaded_files:
        file_bytes = uf.read()
        file_hash = hashlib.md5(file_bytes).hexdigest()
        current_hashes.append(file_hash)
        # Reset file pointer for later reading
        uf.seek(0)
    
    # Only reindex if files have changed
    if current_hashes != st.session_state.file_hashes:
        with st.spinner("Processing and indexing PDFs..."):
            all_chunks: List[str] = []
            all_metas: List[Dict[str, Any]] = []

            for uf in uploaded_files:
                file_bytes = uf.read()
                pairs = load_pdf_chunks_from_bytes(file_bytes, uf.name, chunk_chars, overlap)
                for ch, meta in pairs:
                    all_chunks.append(ch)
                    all_metas.append(meta)

            if not all_chunks:
                st.error("No extractable text found in the uploaded PDFs.")
            else:
                embeddings = embed_texts(all_chunks, embed_model)
                index = build_faiss_index(embeddings)

                st.session_state.index = index
                st.session_state.chunks = all_chunks
                st.session_state.metas = all_metas
                st.session_state.history = []  # reset conversation when new files uploaded
                st.session_state.loaded_files = [uf.name for uf in uploaded_files]
                st.session_state.file_hashes = current_hashes

                st.success(f"Indexed {len(uploaded_files)} file(s) with {len(all_chunks)} chunks.")
    else:
        # Files haven't changed, show current status
        st.info(f"Using cached index for {len(uploaded_files)} file(s) with {len(st.session_state.chunks)} chunks.")

# -----------------------
# Chat interface
# -----------------------
st.subheader("2) Chat")

# Render existing chat history
for msg in st.session_state.history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

user_input = st.chat_input("Ask anything about your PDFs...")

if user_input:
    if st.session_state.index is None:
        st.warning("Please upload and index at least one PDF first.")
    else:
        # Add user message to history and render immediately
        st.session_state.history.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        # Retrieve context
        ctx = retrieve(
            st.session_state.index,
            st.session_state.chunks,
            st.session_state.metas,
            user_input,
            int(k),
            embed_model,
        )

        # Build prompt with context + history
        messages = build_prompt(user_input, ctx, st.session_state.history)

        # Stream generation
        with st.chat_message("assistant"):
            placeholder = st.empty()
            streamed_text = ""
            try:
                stream = ollama.chat(model=gen_model, messages=messages, stream=True, options={"num_ctx": 8192})
                for part in stream:
                    delta = part.get("message", {}).get("content", "")
                    if delta:
                        streamed_text += delta
                        placeholder.markdown(streamed_text)
            except Exception as e:
                streamed_text = f"Error from model: {e}"
                placeholder.markdown(streamed_text)

            # Save assistant message
            st.session_state.history.append({"role": "assistant", "content": streamed_text})

            # Sources / citations
            with st.expander("Sources"):
                for _t, meta, sim, cid in ctx:
                    st.write(f"{format_source(meta, cid)} sim={sim:.3f}")

# -----------------------
# Sidebar state summary
# -----------------------
st.sidebar.markdown("---")
st.sidebar.subheader("Session")
if st.session_state.loaded_files:
    st.sidebar.write("Loaded files:")
    for name in st.session_state.loaded_files:
        st.sidebar.write(f"- {name}")
if st.session_state.index is not None:
    st.sidebar.success(f"Indexed chunks: {len(st.session_state.chunks)}")
else:
    st.sidebar.info("No index yet.")
