import os, pickle, numpy as np, faiss,re
from typing import List, Tuple, Dict, Any
from pypdf import PdfReader
import ollama
from pathlib import Path

DOCS = ["docs/Linux1.pdf", "docs/Linux2.pdf"]
EMBED_MODEL = 'nomic-embed-text'
STORE_DIR = 'rag_store'
CHUNK_CHARS = 1200
OVERLAP = 200

def normalize_ws(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()

def load_text(paths: List[str]) -> str:
    buf = []
    for p in paths:
        if p.lower().endswith(".pdf"):
            r = PdfReader(p)
            for page in r.pages:
                t = page.extract_text() or ""
                buf.append(t)
        else:
            with open(p, 'r', encoding='utf-8', errors='ignore') as f:
                buf.append(f.read())
    return "\n".join(buf)

def split_text(text: str, chunk_chars=1200, overlap=200) -> List[str]:
    text = normalize_ws(text)
    chunks = []
    start = 0

    n=len(text)

    while start < n:
        end = min(len(text), start + chunk_chars)
        chunks.append(text[start:end])
        if end == n:
            break

        #start = end - overlap
        start = max(0,end-overlap)

        #if start < 0: start = 0
        #if end == len(text): break

    return chunks

def load_pdf_chunks(path: str) -> List[Tuple[str, Dict[str, Any]]]:
    out = []
    r = PdfReader(path)
    for page_idx, page in enumerate(r.pages, start=1):
        t = page.extract_text() or ""
        if not t.strip():
            continue
        for i, chunk in enumerate(split_text(t, CHUNK_CHARS, OVERLAP)):
            meta = {
                "file": str(Path(path).name),
                "abs_path": str(Path(path).resolve()),
                "filetype": "pdf",
                "page": page_idx,
                "chunk_in_page": i,
            }
            out.append((chunk, meta))
    return out

def load_textfile_chunks(path: str) -> List[Tuple[str, Dict[str, Any]]]:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        t = f.read()
    out = []
    for i, chunk in enumerate(split_text(t, CHUNK_CHARS, OVERLAP)):
        meta = {
            "file": str(Path(path).name),
           "abs_path": str(Path(path).resolve()),
            "filetype": "text",
            "page": None,
            "chunk_in_page": i,
        }
        out.append((chunk, meta))
    return out

def load_all_chunks(paths: List[str]) -> Tuple[List[str], List[Dict[str, Any]]]:
    chunks, metas = [], []
    for p in paths:
        p = p.strip()
        if not p:
            continue
        ext = Path(p).suffix.lower()
        if ext == ".pdf":
            pairs = load_pdf_chunks(p)
        else:
            pairs = load_textfile_chunks(p)
        for ch, meta in pairs:
            chunks.append(ch)
            metas.append(meta)
    return chunks, metas

def embed_text_ollama(texts: List[str], model=EMBED_MODEL) -> np.ndarray:
    vecs = []

    for t in texts:
        e = ollama.embeddings(model=model, prompt=t)
        vecs.append(e["embedding"])
    arr = np.array(vecs, dtype="float32")
    return arr

def build_faiss_index(emb: np.ndarray) -> faiss.IndexFlatIP:
    faiss.normalize_L2(emb)
    index = faiss.IndexFlatIP(emb.shape[1])
    index.add(emb)
    return index
    
if __name__ == "__main__":
    os.makedirs(STORE_DIR, exist_ok = True)
    
    chunks, metas = load_all_chunks(DOCS)
    if not chunks:
        raise SystemExit("No chunks extracted. Check DOC paths")
    
    print(f"Files: {len(DOCS)} | Total chunks: {len(chunks)}")

    embs = embed_text_ollama(chunks)

    index = build_faiss_index(embs)

    faiss.write_index(index, f"{STORE_DIR}/index.faiss")
    with open(f"{STORE_DIR}/chunks.pkl", "wb") as f:
        pickle.dump(chunks, f)

    with open(f"{STORE_DIR}/metas.pkl", "wb") as f:
        pickle.dump(metas, f)
    print(f"Saved: {STORE_DIR}/index.faiss, chunks.pkl, metas.pkl")