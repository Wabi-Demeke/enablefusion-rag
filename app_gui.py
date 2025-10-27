#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os, json, re, threading, queue, time
from pathlib import Path
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

# ---- Config ----
BASE = Path.home() / "drchoi_workdir"
OUT_DIR = BASE / "rag_dev"
CHUNKS = BASE / "chunks_30.jsonl"          # chunked corpus (text lives here)
META_JSONL = OUT_DIR / "meta.jsonl"        # metadata written by embed_index.py
FAISS_IDX = OUT_DIR / "faiss.index"        # FAISS cosine index (IP on normalized vecs)
EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
TOP_K_DEFAULT = 5

# ---- GUI (tkinter) ----
import tkinter as tk
from tkinter import ttk
from tkinter.scrolledtext import ScrolledText

def highlight_terms(text, query):
    """Return text with simple bracket-highlights for query terms (no LLM)."""
    terms = [t for t in re.findall(r"\w+", query, flags=re.UNICODE) if len(t) > 2]
    out = text
    for t in sorted(set(terms), key=len, reverse=True):
        out = re.sub(rf"(?i)\b({re.escape(t)})\b", r"[\1]", out)
    return out

class RetrieverApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("EnableFusion — Retrieval-Only Search")
        self.geometry("1000x700")

        # Header / model
        header = ttk.Frame(self, padding=8)
        header.pack(fill="x")
        ttk.Label(header, text="Retrieval-Only QA (no LLM)", font=("Segoe UI", 14, "bold")).pack(side="left")
        ttk.Label(header, text=f"  •  Model: {EMBED_MODEL}", foreground="#666").pack(side="left")

        # Query row
        qrow = ttk.Frame(self, padding=(8,4))
        qrow.pack(fill="x")
        ttk.Label(qrow, text="Query:").pack(side="left")
        self.qvar = tk.StringVar()
        self.qentry = ttk.Entry(qrow, textvariable=self.qvar)
        self.qentry.pack(side="left", fill="x", expand=True, padx=6)
        self.kvar = tk.IntVar(value=TOP_K_DEFAULT)
        ttk.Label(qrow, text="Top K:").pack(side="left", padx=(8,2))
        ttk.Spinbox(qrow, from_=1, to=20, textvariable=self.kvar, width=4).pack(side="left")
        self.btn = ttk.Button(qrow, text="Search", command=self.on_search)
        self.btn.pack(side="left", padx=6)

        # Results
        self.out = ScrolledText(self, wrap="word", font=("Consolas", 11))
        self.out.pack(fill="both", expand=True, padx=8, pady=8)

        # Status bar
        self.status = ttk.Label(self, text="Loading index…", anchor="w")
        self.status.pack(fill="x", padx=8, pady=(0,8))

        # Load data in background to keep UI responsive
        self.worker_q = queue.Queue()
        threading.Thread(target=self._load_data, daemon=True).start()
        self.after(100, self._poll_worker)

        # Bind enter key
        self.bind("<Return>", lambda e: self.on_search())

    def log(self, msg):
        self.status.config(text=msg)
        self.status.update_idletasks()

    def _load_data(self):
        t0 = time.time()
        # Load meta
        meta = [json.loads(l) for l in open(META_JSONL, "r", encoding="utf-8")]
        # Load chunk texts (small for the 30-file pilot; OK to keep in memory)
        texts = [json.loads(l)["text"] for l in open(CHUNKS, "r", encoding="utf-8")]
        # Load FAISS
        index = faiss.read_index(str(FAISS_IDX))
        # Embedder
        model = SentenceTransformer(EMBED_MODEL)
        self.worker_q.put(("loaded", (model, index, meta, texts, time.time()-t0)))

    def _poll_worker(self):
        try:
            kind, payload = self.worker_q.get_nowait()
        except queue.Empty:
            self.after(100, self._poll_worker)
            return
        if kind == "loaded":
            self.model, self.index, self.meta, self.texts, dt = payload
            self.log(f"Index ready · {len(self.meta)} chunks · loaded in {dt:.1f}s")
            self.btn.config(state="normal")
            self.qentry.focus_set()
        elif kind == "results":
            query, hits, dt = payload
            self._render_results(query, hits, dt)
            self.btn.config(state="normal")
            self.qentry.focus_set()
        self.after(100, self._poll_worker)

    def on_search(self):
        if not hasattr(self, "model"):
            return
        query = self.qvar.get().strip()
        if not query:
            return
        self.btn.config(state="disabled")
        self.log("Searching…")
        top_k = max(1, int(self.kvar.get()))
        threading.Thread(target=self._search_thread, args=(query, top_k), daemon=True).start()

    def _search_thread(self, query, top_k):
        t0 = time.time()
        qv = self.model.encode([query], normalize_embeddings=True).astype("float32")
        scores, ids = self.index.search(qv, top_k)
        hits = []
        for s, i in zip(scores[0], ids[0]):
            if i == -1: continue
            m = self.meta[i]
            text = self.texts[i]
            hits.append((float(s), int(i), m, text))
        self.worker_q.put(("results", (query, hits, time.time()-t0)))

    def _render_results(self, query, hits, dt):
        self.out.delete("1.0", "end")
        if not hits:
            self.out.insert("end", f"No results.\n")
            self.log("No results")
            return
        self.out.insert("end", f"Top {len(hits)} results for: {query}\n")
        self.out.insert("end", f"(retrieved in {dt:.2f}s, model={EMBED_MODEL})\n\n")
        for rank, (score, idx, m, text) in enumerate(hits, 1):
            self.out.insert("end", f"{rank}. score={score:.3f} | {m['source']} (chunk {m['chunk_idx']})\n", "hdr")
            snippet = text[:1200]  # truncate display
            snippet = highlight_terms(snippet, query)
            self.out.insert("end", snippet + "\n\n")
        self.out.tag_config("hdr", font=("Segoe UI", 11, "bold"))
        self.log(f"Done · {len(hits)} hits · {dt:.2f}s")

if __name__ == "__main__":
    # pre-flight checks
    missing = []
    for p in (FAISS_IDX, META_JSONL, CHUNKS):
        if not p.exists():
            missing.append(str(p))
    if missing:
        raise SystemExit("Missing required files:\n- " + "\n- ".join(missing) +
                         "\nRun embed_index.py first to create the FAISS index & meta.")
    app = RetrieverApp()
    app.mainloop()
