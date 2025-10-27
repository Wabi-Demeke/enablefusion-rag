import sys, os
sys.path.append(os.path.dirname(__file__))

from sentence_transformers import SentenceTransformer
import numpy as np, json
from pathlib import Path

from config import EMBED_MODEL, CHUNKS_FILE, INDEX_PATH, META_PATH

# Load embedder
model = SentenceTransformer(EMBED_MODEL)

# --- Load chunks and build in-memory index ---
texts, metas, vectors = [], [], []

for line in open(CHUNKS_FILE, "r", encoding="utf-8"):
    rec = json.loads(line)
    texts.append(rec["text"])
    metas.append({"id": rec["id"], "source": rec["source"]})

# Encode all chunks once (if you haven’t already built FAISS)
print("Embedding", len(texts), "chunks ...")
vectors = model.encode(texts, normalize_embeddings=True, show_progress_bar=True)

# Optional: save embeddings for reuse
np.save(BASE / "rag_dev" / "embeddings.npy", vectors)
with open(META_PATH, "w", encoding="utf-8") as f:
    for m in metas:
        f.write(json.dumps(m) + "\n")
