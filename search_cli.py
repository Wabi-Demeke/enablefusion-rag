# ~/drchoi_workdir/rag_dev/search_cli.py
import os, json, numpy as np, re
from pathlib import Path
from sentence_transformers import SentenceTransformer
import faiss

BASE = Path.home() / "drchoi_workdir"
OUT_DIR = BASE / "rag_dev"
EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

CHUNKS = BASE / "chunks_30.jsonl"               # <-- add
texts = [json.loads(l)["text"] for l in open(CHUNKS, "r", encoding="utf-8")]  # <-- add

META_JSONL = OUT_DIR / "meta.jsonl"
FAISS_IDX = OUT_DIR / "faiss.index"

meta = [json.loads(l) for l in open(META_JSONL, "r", encoding="utf-8")]
index = faiss.read_index(str(FAISS_IDX))
model = SentenceTransformer(EMBED_MODEL)

def highlight(text, query, width=600):
    # very simple term highlighter (no LLM 🙂
    terms = [t for t in re.findall(r"\w+", query, flags=re.UNICODE) if len(t) > 2]
    snippet = text[:width]
    for t in set(terms):
        snippet = re.sub(rf"(?i)\b({re.escape(t)})\b", r"[\1]", snippet)
    return snippet

def search(query, top_k=5):
    qv = model.encode([query], normalize_embeddings=True).astype("float32")
    scores, ids = index.search(qv, top_k)
    hits = []
    for s, i in zip(scores[0], ids[0]):
        if i == -1: continue
        hits.append((float(s), i, meta[i]))
    return hits

if __name__ == "__main__":
    while True:
        try:
            q = input("\nQuery (enter to exit): ").strip()
        except EOFError:
            break
        if not q: break
        hits = search(q, top_k=5)
        print(f"\nTop {len(hits)} results for: {q}")
        for rank, (score, idx, m) in enumerate(hits, 1):
            print(f"\n{rank}. score={score:.3f} | {m['source']} (chunk {m['chunk_idx']})")
            print(highlight(texts[idx], q))   # <-- show excerpt with simple highlights
            print("...")
