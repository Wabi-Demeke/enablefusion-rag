# ~/drchoi_workdir/rag_dev/embed_index.py
import os, glob, json
from pathlib import Path
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

BASE = Path.home() / "drchoi_workdir"
OUT_DIR = BASE / "rag_dev"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# --- Inputs / outputs ---
# Prefer CHUNKS_FILE if set; else pick latest chunks_*.jsonl; else fallback to chunks_30.jsonl
ENV_CHUNKS = os.getenv("CHUNKS_FILE")
if ENV_CHUNKS:
    CHUNKS = Path(ENV_CHUNKS)
else:
    cand = sorted(glob.glob(str(BASE / "chunks_*.jsonl")))
    CHUNKS = Path(cand[-1]) if cand else (BASE / "chunks_30.jsonl")

EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
EMB_NPY   = OUT_DIR / "embeddings.npy"
META_JSONL= OUT_DIR / "meta.jsonl"
FAISS_IDX = OUT_DIR / "faiss.index"

# --- Params ---
BATCH_SIZE = int(os.getenv("EMBED_BATCH", "256"))  # tune for your GPU/CPU
NORMALIZE  = True  # cosine via IP on normalized vectors

def load_chunks(path: Path):
    texts, metas = [], []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            texts.append(r["text"])
            metas.append({"id": r["id"], "source": r["source"], "chunk_idx": r["chunk_idx"]})
    return texts, metas

def embed_in_batches(model, texts, batch_size=BATCH_SIZE, normalize=NORMALIZE):
    # returns float32 array [N, D]
    vecs = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        v = model.encode(batch, normalize_embeddings=normalize, show_progress_bar=False)
        if v.dtype != np.float32:
            v = v.astype("float32")
        vecs.append(v)
    return np.vstack(vecs) if vecs else np.zeros((0, 384), dtype="float32")

def main():
    if not CHUNKS.exists():
        raise FileNotFoundError(f"Chunks file not found: {CHUNKS}")

    print(f"Using chunks: {CHUNKS}")
    texts, metas = load_chunks(CHUNKS)
    n = len(texts)
    if n == 0:
        raise RuntimeError("No records in chunks JSONL.")

    print(f"Loaded {n} chunks")
    model = SentenceTransformer(EMBED_MODEL)
    print(f"Embedding with: {EMBED_MODEL} (batch={BATCH_SIZE}, normalize={NORMALIZE})")

    X = embed_in_batches(model, texts)
    if X.shape[0] != n:
        raise RuntimeError(f"Embedding count mismatch: {X.shape[0]} vs {n}")

    # Save embeddings + meta
    np.save(EMB_NPY, X)  # float32
    with META_JSONL.open("w", encoding="utf-8") as f:
        for m in metas:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")

    # Build FAISS (cosine via Inner Product on normalized vectors)
    d = X.shape[1]
    index = faiss.IndexFlatIP(d)
    index.add(X)
    faiss.write_index(index, str(FAISS_IDX))

    # Report
    print("Saved:")
    print(" ", EMB_NPY)
    print(" ", META_JSONL)
    print(" ", FAISS_IDX)
    print(f"Vectors in index: {index.ntotal}")

if __name__ == "__main__":
    main()
