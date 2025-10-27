#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os, json, re, time
from pathlib import Path
from typing import List, Dict, Any, Tuple

import numpy as np
import faiss
import requests
from fastapi import FastAPI, Query, Body
from fastapi.responses import HTMLResponse, JSONResponse, Response
from fastapi.middleware.cors import CORSMiddleware
from sentence_transformers import SentenceTransformer

# ─────────────────────────────────────────────────────────────
# Paths & Config
# ─────────────────────────────────────────────────────────────
BASE = Path.home() / "drchoi_workdir"
OUT_DIR = BASE / "rag_dev"
CHUNKS = BASE / "chunks_30.jsonl"
META_JSONL = OUT_DIR / "meta.jsonl"
FAISS_IDX = OUT_DIR / "faiss.index"

EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

# ─────────────────────────────────────────────────────────────
# LLM Provider (Ollama local by default, easy switch to OpenAI)
# ─────────────────────────────────────────────────────────────
# Set LLM_PROVIDER to "ollama" (default) or "openai"
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama").lower().strip()

# --- OLLAMA (default, local-only) ---
# If using Ollama, ensure its OpenAI-compatible server is running (e.g., port 11434)
#OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "mistral:latest")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "gpt-oss:20b") 
OLLAMA_BASE_URL = os.getenv("LLM_BASE_URL", "http://localhost:11434/v1").strip()

# --- OPENAI (optional, when you have a key) ---
# 1) export LLM_PROVIDER=openai
# 2) export OPENAI_API_KEY=sk-...
# 3) (optional) export OPENAI_MODEL=gpt-4o-mini
# 4) (optional) export LLM_BASE_URL=https://api.openai.com/v1
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip()
OPENAI_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1").strip()

# Normalize chosen provider config
if LLM_PROVIDER == "ollama":
    MODEL_NAME = OLLAMA_MODEL
    LLM_BASE_URL = OLLAMA_BASE_URL
    # Enforce localhost to prevent accidental egress
    if not re.match(r"^https?://(localhost|127\.0\.0\.1)(:\d+)?/v1/?$", LLM_BASE_URL):
        raise RuntimeError(f"Refusing to start: OLLAMA LLM_BASE_URL must be local /v1. Got: {LLM_BASE_URL}")
elif LLM_PROVIDER == "openai":
    MODEL_NAME = OPENAI_MODEL
    LLM_BASE_URL = OPENAI_BASE_URL or "https://api.openai.com/v1"
    if not OPENAI_API_KEY:
        raise RuntimeError("OPENAI_API_KEY is required when LLM_PROVIDER=openai.")
else:
    raise RuntimeError("LLM_PROVIDER must be 'ollama' or 'openai'.")

print(f"[LLM] provider={LLM_PROVIDER} base={LLM_BASE_URL} model={MODEL_NAME}")

# ─────────────────────────────────────────────────────────────
# Retrieval UX knobs
# ─────────────────────────────────────────────────────────────
TOP_K_DEFAULT = 5
CANDIDATES = 40
SNIPPET_SENT_BEFORE = 1
SNIPPET_SENT_AFTER = 2
SNIPPET_CHAR_MAX = 1200
PER_DOC_MAX = 2
MMR_LAMBDA = 0.7

ACRONYM_MAP = {
    r"\bVV\b": "Vacuum Vessel",
    r"\bNCR\b": "Non-Conformance Report",
    r"\bIO\b": "ITER Organization",
    r"\bITER\b": "International Thermonuclear Experimental Reactor",
    r"\bHHI\b": "Hyundai Heavy Industries",
    r"\bPAUT\b": "Phased Array Ultrasonic Testing",
}

# ─────────────────────────────────────────────────────────────
# App
# ─────────────────────────────────────────────────────────────
app = FastAPI(title="EnableFusion RAG — Answer + Sources (Local-first)", version="0.6")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_credentials=True,
    allow_methods=["*"], allow_headers=["*"],
)

class State:
    model: SentenceTransformer = None
    index: faiss.Index = None
    meta: List[Dict[str, Any]] = []
    texts: List[str] = []
state = State()

# ─────────────────────────────────────────────────────────────
# Text utilities (LLM-free shaping)
# ─────────────────────────────────────────────────────────────
_sentence_splitter = re.compile(r'(?<=[\.!?])\s+(?=[A-Z0-9])')

def split_sentences(text: str) -> List[str]:
    s = re.sub(r'\s+', ' ', text).strip()
    return _sentence_splitter.split(s) if s else []

def clean_boilerplate(s: str) -> str:
    s = re.sub(r'Page\s+\d+\s+de?\s+\d+.*?FINAL REPORT', '', s, flags=re.I)
    s = re.sub(r'DISCLAIMER\s*:\s*UNCONTROLLED WHEN PRINTED.*?IDM', ' ', s, flags=re.I)
    s = re.sub(r'\s+', ' ', s).strip()
    return s

def highlight_terms(text: str, query: str) -> str:
    terms = [t for t in re.findall(r"\w+", query, flags=re.UNICODE) if len(t) > 2]
    out = text
    for t in sorted(set(terms), key=len, reverse=True):
        out = re.sub(rf"(?i)\b({re.escape(t)})\b", r"[\1]", out)
    return out

def expand_acronyms_once(text: str) -> str:
    out = text
    for pat, full in ACRONYM_MAP.items():
        m = re.search(pat, out)
        if m:
            start, end = m.span()
            out = out[:end] + f" ({full})" + out[end:]
    return out

def find_best_span(sentences: List[str], query: str) -> Tuple[int, int]:
    q_terms = [t.lower() for t in re.findall(r"\w+", query) if len(t) > 2]
    if not sentences:
        return 0, 0
    scores = []
    for i, s in enumerate(sentences):
        txt = s.lower()
        hits = sum(1 for t in q_terms if t in txt)
        scores.append((hits, i))
    scores.sort(reverse=True)
    best_hits, best_i = scores[0]
    if best_hits == 0:
        return 0, min(len(sentences)-1, 1)
    start = max(0, best_i - SNIPPET_SENT_BEFORE)
    end = min(len(sentences)-1, best_i + SNIPPET_SENT_AFTER)
    return start, end

def make_snippet_cleaned(raw_text: str, query: str) -> str:
    sentences = split_sentences(raw_text)
    s, e = find_best_span(sentences, query)
    snippet = " ".join(sentences[s:e+1]) if sentences else raw_text[:SNIPPET_CHAR_MAX]
    snippet = clean_boilerplate(snippet)
    snippet = snippet[:SNIPPET_CHAR_MAX]
    snippet = expand_acronyms_once(snippet)
    snippet = highlight_terms(snippet, query)
    return snippet

def make_snippet_raw(raw_text: str, query: str) -> str:
    snippet = re.sub(r'\s+', ' ', raw_text).strip()[:SNIPPET_CHAR_MAX]
    snippet = highlight_terms(snippet, query)
    return snippet

def mmr_indices(q_vec: np.ndarray, cand_vecs: np.ndarray, k: int, lambd: float = MMR_LAMBDA) -> List[int]:
    if cand_vecs.shape[0] <= k:
        return list(range(cand_vecs.shape[0]))
    selected = []
    candidates = list(range(cand_vecs.shape[0]))
    rel = cand_vecs @ q_vec
    while candidates and len(selected) < k:
        if not selected:
            i = int(np.argmax(rel[candidates]))
            selected.append(candidates.pop(i))
            continue
        div = []
        for j, idx in enumerate(candidates):
            sim_to_sel = np.max(cand_vecs[idx] @ cand_vecs[selected].T)
            score = lambd * rel[idx] - (1 - lambd) * sim_to_sel
            div.append(score)
        i = int(np.argmax(div))
        selected.append(candidates.pop(i))
    return selected

# ─────────────────────────────────────────────────────────────
# Startup
# ─────────────────────────────────────────────────────────────
@app.on_event("startup")
def load_everything():
    missing = [p for p in (FAISS_IDX, META_JSONL, CHUNKS) if not p.exists()]
    if missing:
        raise RuntimeError("Missing files:\n- " + "\n- ".join(map(str, missing)))

    with open(META_JSONL, "r", encoding="utf-8") as f:
        state.meta = [json.loads(l) for l in f]
    with open(CHUNKS, "r", encoding="utf-8") as f:
        state.texts = [json.loads(l)["text"] for l in f]

    state.index = faiss.read_index(str(FAISS_IDX))
    state.model = SentenceTransformer(EMBED_MODEL)
    print(f"[Startup] Loaded {len(state.texts)} text chunks, model={EMBED_MODEL}")

# ─────────────────────────────────────────────────────────────
# Home (modern UI with chat, bigger input, send button)
# ─────────────────────────────────────────────────────────────
@app.get("/", response_class=HTMLResponse)
def home():
    llm_badge = f"{LLM_PROVIDER.upper()} · {('LOCAL' if LLM_PROVIDER=='ollama' else 'CLOUD')}"
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/><meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>EnableFusion — RAG: Answer + Sources</title>
<style>
:root {{
  --bg:#0b1020; --card:#0f172a; --ink:#e5e7eb; --muted:#94a3b8; --acc:#2563eb; --border:#1f2937;
}}
* {{ box-sizing:border-box }}
body {{ margin:0; font:16px/1.5 system-ui, -apple-system, Segoe UI, Roboto, Helvetica, Arial; background:var(--bg); color:var(--ink) }}
header {{ padding:16px 20px; background:var(--card); border-bottom:1px solid var(--border) }}
h1 {{ margin:0; font-size:18px }}
.subtle {{ color:var(--muted); font-size:13px }}
.wrap {{ padding:16px 20px; max-width:1200px; margin:auto }}
.row {{ display:flex; gap:10px; align-items:center; margin:12px 0; flex-wrap:wrap }}
textarea#q {{
  width:100%; min-height:120px; padding:12px 14px; border-radius:12px; border:1px solid var(--border);
  background:#0a0f1e; color:var(--ink); outline:none; resize:vertical; font:15px/1.5 system-ui, -apple-system, Segoe UI, Roboto, Helvetica, Arial;
}}
label.opt {{ display:flex; align-items:center; gap:6px; padding:6px 10px; background:#0a0f1e; border:1px solid var(--border); border-radius:10px; color:var(--muted) }}
button.primary {{
  padding:10px 14px; background:var(--acc); border:0; color:white; border-radius:10px; cursor:pointer; font-weight:600;
}}
button.ghost {{ padding:8px 12px; background:#0a0f1e; border:1px solid var(--border); color:var(--ink); border-radius:10px; cursor:pointer }}
button:disabled {{ opacity:.6; cursor:not-allowed }}
.grid {{ display:grid; grid-template-columns:1.5fr .5fr; gap:14px }}
.card {{ background:var(--card); border:1px solid var(--border); border-radius:14px; padding:14px }}
.card h3 {{ margin:0 0 8px 0; font-size:16px }}
.meta {{ color:var(--muted); font-size:13px }}
.score {{ font-family:ui-monospace, SFMono-Regular, Menlo, monospace; color:#a5b4fc }}
.snip {{ white-space:pre-wrap; margin-top:8px }}
.badges {{ display:flex; gap:8px; flex-wrap:wrap }}
.kv {{ display:flex; gap:10px; flex-wrap:wrap; color:var(--muted); font-size:13px }}
.actions {{ display:flex; gap:8px; flex-wrap:wrap; align-items:center }}
.chat {{ display:flex; flex-direction:column; gap:10px; max-height:60vh; overflow:auto }}
.msg {{ border:1px solid var(--border); border-radius:12px; padding:10px }}
.msg.user {{ border-color:#334155; background:#0a0f1e }}
.msg.assistant {{ border-color:#374151; background:#0f172a }}
hr.sep {{ border:0; border-top:1px solid var(--border); margin:10px 0 }}
.small {{ font-size:12px; color:var(--muted) }}
</style>
</head>
<body>
<header>
  <h1>EnableFusion — Retrieval with {llm_badge}</h1>
  <div class="subtle">Embed model: {EMBED_MODEL} · Base: {LLM_BASE_URL} · Model: {MODEL_NAME}</div>
</header>
<div class="wrap">
  <div class="row" style="width:100%">
    <textarea id="q" placeholder="Ask anything (e.g., VV Sector S6 dimensional deviations). Shift+Enter for newline; Enter to send."></textarea>
    <div class="actions" style="width:100%">
      <label class="opt">Top K <input id="k" type="number" min="1" max="20" value="{TOP_K_DEFAULT}" style="width:72px;background:#0a0f1e;color:var(--ink);border:1px solid var(--border);border-radius:8px;padding:4px 6px"></label>
      <label class="opt"><input id="useLLM" type="checkbox" checked/> LLM Answer</label>
      <label class="opt">
        Snippet:
        <select id="mode" style="background:#0a0f1e;color:var(--ink);border:1px solid var(--border);border-radius:8px;padding:4px 6px">
          <option value="clean">Cleaned</option>
          <option value="raw">Raw</option>
        </select>
      </label>
      <button id="send" class="primary">Send</button>
      <button id="copyAnswer" class="ghost">Copy Answer</button>
      <button id="downloadMD" class="ghost">Download .md</button>
      <div id="status" class="subtle">Ready</div>
    </div>
  </div>

  <div class="grid">
    <div class="card">
      <h3>Conversation</h3>
      <div id="chat" class="chat"></div>
    </div>
    <div class="card">
      <h3>Top Sources</h3>
      <div class="kv"><div>Showing: <span id="modeBadge">Cleaned</span></div></div>
      <div id="results"></div>
    </div>
  </div>
</div>

<script>
const q = document.getElementById('q');
const k = document.getElementById('k');
const sendBtn = document.getElementById('send');
const useLLM = document.getElementById('useLLM');
const modeSel = document.getElementById('mode');
const modeBadge = document.getElementById('modeBadge');
const results = document.getElementById('results');
const statusEl = document.getElementById('status');
const copyBtn = document.getElementById('copyAnswer');
const dlBtn = document.getElementById('downloadMD');
const chatEl = document.getElementById('chat');

let lastPayload = null; // store for copy/download
let history = [];       // [{{role:'user'|'assistant', content:'...'}}]

function setStatus(t){{ statusEl.textContent = t; }}
function addMsg(role, text){{
  const div = document.createElement('div');
  div.className = 'msg ' + role;
  div.innerHTML = `<div class="small">${{role}}</div><div class="snip">${{text}}</div>`;
  chatEl.appendChild(div);
  chatEl.scrollTop = chatEl.scrollHeight;
}}

function renderSources(data, mode){{
  modeBadge.textContent = (mode === "raw" ? "Raw" : "Cleaned");
  results.innerHTML = "";
  (data.hits||[]).forEach((h,i)=>{{
    const snip = (mode === "raw") ? (h.raw_snippet || h.snippet) : (h.snippet || h.raw_snippet);
    const div = document.createElement('div');
    div.className = 'card';
    div.style.marginBottom = '10px';
    div.innerHTML = `
      <div><span class="score">${{(h.score||0).toFixed(3)}}</span> · <span class="meta">${{h.source}} (chunk ${{h.chunk_idx}})</span></div>
      <div class="snip">${{snip}}</div>
    `;
    results.appendChild(div);
  }});
}}

async function send() {{
  const query = q.value.trim();
  const topk = parseInt(k.value || "{TOP_K_DEFAULT}");
  const mode = modeSel.value; // clean|raw
  const wantLLM = !!useLLM.checked;
  if(!query) return;

  addMsg('user', query);
  history.push({{role:'user', content: query}});
  q.value = '';

  sendBtn.disabled = true; setStatus("Retrieving…"); results.innerHTML = "";

  try {{
    const body = JSON.stringify({{ history }});
    const url = `/qa?q=${{encodeURIComponent(query)}}&k=${{topk}}&mode=${{mode}}&llm=${{wantLLM?"1":"0"}}`;

    const res = await fetch(url, {{
      method: 'POST',
      headers: {{ 'Content-Type': 'application/json' }},
      body
    }});
    const data = await res.json();
    lastPayload = {{ query, topk, mode, llm: wantLLM, data }};
    renderSources(data, mode);

    const text = data.answer || "(LLM disabled or unavailable — showing sources only)";
    addMsg('assistant', text);
    history.push({{role:'assistant', content: text}});

    setStatus(`Done in ${{ (data.elapsed||0).toFixed ? data.elapsed.toFixed(2) : data.elapsed }}s`);
  }} catch (e) {{
    setStatus("Error: " + e);
    addMsg('assistant', "(Error) " + e);
  }} finally {{
    sendBtn.disabled = false;
  }}
}}

async function copyAnswer(){{
  const msgs = chatEl.querySelectorAll('.msg.assistant .snip');
  if(!msgs.length) return;
  const text = msgs[msgs.length-1].textContent || "";
  await navigator.clipboard.writeText(text);
  setStatus("Answer copied to clipboard");
}}

async function downloadMD(){{
  if(!lastPayload) return;
  const {{ query, topk, mode, llm }} = lastPayload;
  const res = await fetch(`/qa_md?q=${{encodeURIComponent(query)}}&k=${{topk}}&mode=${{mode}}&llm=${{llm?"1":"0"}}`);
  const md = await res.text();
  const blob = new Blob([md], {{type:"text/markdown;charset=utf-8"}});
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = `answer_${{Date.now()}}.md`;
  document.body.appendChild(a); a.click(); a.remove();
}}

sendBtn.addEventListener('click', send);
q.addEventListener('keydown', e=>{{
  if (e.key === 'Enter' && !e.shiftKey) {{ e.preventDefault(); send(); }}
}});
copyBtn.addEventListener('click', copyAnswer);
dlBtn.addEventListener('click', downloadMD);
modeSel.addEventListener('change', ()=>{{ if(lastPayload) renderSources(lastPayload.data, modeSel.value); }});
</script>
</body>
</html>"""

# ─────────────────────────────────────────────────────────────
# Retrieval core (shared)
# ─────────────────────────────────────────────────────────────
def retrieve_hits_internal(query: str, k: int):
    # dense candidates
    qv = state.model.encode([query], normalize_embeddings=True).astype("float32")
    scores, ids = state.index.search(qv, min(CANDIDATES, len(state.meta)))
    cand = []
    for s, i in zip(scores[0], ids[0]):
        if i == -1: continue
        m = state.meta[i]
        raw = state.texts[i]
        cand.append({"i": int(i), "score": float(s), "meta": m, "raw": raw})
    if not cand:
        return qv, []

    # snippets (clean + raw)
    for c in cand:
        c["clean_snippet"] = make_snippet_cleaned(c["raw"], query)
        c["raw_snippet"] = make_snippet_raw(c["raw"], query)

    # per-doc cap
    per_doc, grouped = {}, []
    for c in sorted(cand, key=lambda x: x["score"], reverse=True):
        src = c["meta"]["source"]
        if per_doc.get(src, 0) >= PER_DOC_MAX: continue
        grouped.append(c); per_doc[src] = per_doc.get(src, 0) + 1

    # MMR diversity over cleaned snippets
    snippets = [g["clean_snippet"] for g in grouped]
    snip_vecs = state.model.encode(snippets, normalize_embeddings=True)
    sel_idx = mmr_indices(qv[0], snip_vecs, k=min(k, len(grouped)), lambd=MMR_LAMBDA)
    final = [grouped[i] for i in sel_idx]
    final.sort(key=lambda x: x["score"], reverse=True)
    return qv, final

def build_hits_payload(final, mode: str):
    hits = []
    for f in final:
        hits.append({
            "score": f["score"],
            "idx": f["i"],
            "chunk_idx": int(f["meta"]["chunk_idx"]),
            "source": f["meta"]["source"],
            "snippet": f["clean_snippet"],          # default cleaned
            "raw_snippet": f["raw_snippet"],        # also send raw
        })
    return hits

# ─────────────────────────────────────────────────────────────
# Retrieval-only endpoint
# ─────────────────────────────────────────────────────────────
@app.get("/search")
def search(q: str = Query(..., min_length=1),
           k: int = Query(TOP_K_DEFAULT, ge=1, le=20),
           mode: str = Query("clean", pattern="^(clean|raw)$")):
    t0 = time.time()
    _, final = retrieve_hits_internal(q, k)
    hits = build_hits_payload(final, mode)
    return JSONResponse({"query": q, "hits": hits, "elapsed": time.time()-t0})

# ─────────────────────────────────────────────────────────────
# QA endpoint — returns Answer + Sources (POST, supports history)
# ─────────────────────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────
# QA endpoint — returns Answer + Sources (POST, supports history)
# ─────────────────────────────────────────────────────────────
from typing import List, Dict
from fastapi import Body, Query

@app.post("/qa")
def qa(
    q: str = Query(..., min_length=1),
    k: int = Query(TOP_K_DEFAULT, ge=1, le=20),
    mode: str = Query("clean", pattern="^(clean|raw)$"),
    llm: int = Query(0),
    # 👇 This is the key line
    history: List[Dict[str, str]] = Body(default=None, embed=True),
):
    t0 = time.time()
    _, final = retrieve_hits_internal(q, k)
    hits = build_hits_payload(final, mode)

    if not hits:
        return JSONResponse({
            "query": q, "hits": [],
            "answer": "(No context retrieved — check FAISS index or query wording.)",
            "elapsed": time.time()-t0
        })

    answer = None
    if llm and LLM_BASE_URL and MODEL_NAME:
        try:
            answer = llm_answer(q, hits, history or [])
        except Exception as e:
            answer = f"(LLM error, sources shown) {type(e).__name__}: {e}"

    return JSONResponse({
        "query": q, "hits": hits,
        "answer": answer or "(No LLM answer; showing sources only.)",
        "elapsed": time.time()-t0
    })


# ─────────────────────────────────────────────────────────────
# Markdown download endpoint — regenerates answer & sources
# (kept simple as GET; no history threading here)
# ─────────────────────────────────────────────────────────────
@app.get("/qa_md")
def qa_md(q: str = Query(..., min_length=1),
          k: int = Query(TOP_K_DEFAULT, ge=1, le=20),
          mode: str = Query("clean", pattern="^(clean|raw)$"),
          llm: int = Query(0)):
    _, final = retrieve_hits_internal(q, k)
    hits = build_hits_payload(final, mode)
    answer = None
    if llm and LLM_BASE_URL and MODEL_NAME:
        try:
            answer = llm_answer(q, hits, history=[])
        except Exception as e:
            answer = f"(LLM error, sources shown) {type(e).__name__}: {e}"

    md = []
    md.append(f"# Answer\n")
    md.append(answer if answer else "_(LLM disabled or not available — sources below)_")
    md.append("\n\n# Sources\n")
    for i, h in enumerate(hits, 1):
        snip = h["snippet"] if mode=="clean" else (h.get("raw_snippet") or h["snippet"])
        md.append(f"**[{i}]** `{h['source']}` (chunk {h['chunk_idx']})  \n")
        md.append(f"> {snip}\n\n")
    body = "".join(md)
    return Response(content=body, media_type="text/markdown; charset=utf-8",
                    headers={"Content-Disposition": f"attachment; filename=\"answer_{int(time.time())}.md\""})

# ─────────────────────────────────────────────────────────────
# LLM call (Ollama local by default; OpenAI when selected)
# ─────────────────────────────────────────────────────────────
def llm_answer(query: str, hits: List[Dict[str, Any]], history: List[Dict[str, str]]) -> str:
    """
    Local Ollama first; optional OpenAI support (commented for later).
    """
    blocks = []
    for i, h in enumerate(hits, 1):
        snip = h.get("snippet") or h.get("raw_snippet") or ""
        blocks.append(f"[{i}] {snip}\n(Source: {h['source']}, chunk {h['chunk_idx']})")
    context = "\n\n".join(blocks)

    system = (
        "You are a precise technical assistant. "
        "Answer ONLY using the provided context. If missing, say you don't know. "
        "Cite sources using bracket numbers like [1], [2]. Be concise (2–5 sentences)."
    )

    # Build messages: system → history → user w/ context
    messages = [{"role": "system", "content": system}]
    for m in history:
        r = m.get("role", "")
        if r in ("user", "assistant"):
            messages.append({"role": r, "content": m.get("content", "")})
    user_msg = f"Question: {query}\n\nContext:\n{context}\n\nInstructions: Use only the context above. Cite with [#]."
    messages.append({"role": "user", "content": user_msg})

    payload = {
        "model": MODEL_NAME,
        "messages": messages,
        "temperature": 0.2,
        "max_tokens": 500,
        "stream": False,
    }

    headers = {"Content-Type": "application/json"}
    url = f"{LLM_BASE_URL}/chat/completions"

    # --- Optional OpenAI usage (keep commented until you have a key) ---
    # if LLM_PROVIDER == "openai":
    #     headers["Authorization"] = f"Bearer {OPENAI_API_KEY}"
    #     url = "https://api.openai.com/v1/chat/completions"
    # ------------------------------------------------------------------

    r = requests.post(url, headers=headers, json=payload, timeout=90)
    if not r.ok:
        return f"(LLM HTTP {r.status_code}) {r.text}"
    data = r.json()
    return data["choices"][0]["message"]["content"].strip()
