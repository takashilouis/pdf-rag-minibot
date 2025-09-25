# chat_rag.py
import pickle
import faiss
import numpy as np
import ollama
from typing import List, Dict, Any, Tuple

STORE_DIR = "rag_store"
GEN_MODEL = "llama3.1:8b"
EMBED_MODEL = "nomic-embed-text"

SYSTEM_PROMPT = (
    "You are a precise assistant. Use only the provided context. "
    "Cite sources as [file | page | chunk]. If unsure, say you are unsure."
)

def load_store():
    index = faiss.read_index(f"{STORE_DIR}/index.faiss")
    chunks = pickle.load(open(f"{STORE_DIR}/chunks.pkl", "rb"))
    metas = pickle.load(open(f"{STORE_DIR}/metas.pkl", "rb"))
    return index, chunks, metas

def embed_query(q: str, model=EMBED_MODEL) -> np.ndarray:
    v = ollama.embeddings(model=model, prompt=q)["embedding"]
    v = np.array(v, dtype="float32")[None, :]
    faiss.normalize_L2(v)
    return v

def retrieve(query: str, k=5) -> List[Tuple[str, Dict[str, Any], float, int]]:
    index, chunks, metas = load_store()
    qv = embed_query(query)
    sims, ids = index.search(qv, k)
    out = []
    for rank, idx in enumerate(ids[0]):
        if idx == -1:
            continue
        out.append((chunks[idx], metas[idx], float(sims[0][rank]), idx))
    return out

def format_source(meta: Dict[str, Any], chunk_id: int) -> str:
    file = meta.get("file")
    page = meta.get("page")
    if page:
        return f"[{file} | p.{page} | chunk {chunk_id}]"
    return f"[{file} | chunk {chunk_id}]"

def build_prompt(user_q: str, ctx: List[Tuple[str, Dict[str, Any], float, int]], max_ctx_chars=5000):
    # trim context budget
    budget = max_ctx_chars
    selected = []
    for text, meta, sim, cid in ctx:
        t = text[: min(len(text), max(200, budget // max(1, len(ctx))))]
        selected.append((t, meta, sim, cid))
    # assemble
    ctx_blocks = []
    for t, m, _s, cid in selected:
        ctx_blocks.append(f"{format_source(m, cid)}\n{t}")
    ctx_text = "\n\n".join(ctx_blocks)
    user = f"Question: {user_q}\n\nContext:\n{ctx_text}\n\nAnswer:"
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ], selected

def answer(query: str,k=5,model=GEN_MODEL, max_ctx_chars=5000):
    ctx = retrieve(query, k=k)
    msgs, used = build_prompt(query,ctx,max_ctx_chars=max_ctx_chars)
    resp = ollama.chat(model=model, messages=msgs, options={"num_ctx": 8192})
    return resp["message"]["content"], used

if __name__ == "__main__":
    print("Local RAG. Type an empty line to exit.")
    while True:
        q = input("\nAsk: ").strip()
        if not q: 
            break
        out, used = answer(q,k=5)
        print("\n=== Answer ===\n", out)
        print("\n=== Sources ===")
        for _t,m, s, cid in used:
            print(f"{format_source(m,cid)} sim={s:.3f}")