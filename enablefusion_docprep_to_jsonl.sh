#!/usr/bin/env bash
# enablefusion_docprep_to_jsonl.sh
# End-to-end: mount NTFS drive → inventory → parse to TXT → chunk → JSONL for vector DB
# OCR is DISABLED for speed (PDFs assumed to contain text)

set -euo pipefail

### ───── 0) CONFIG ──────────────────────────────────────────────────────────────
LABEL="${LABEL:-My Passport}"           # NTFS label of the external drive
MOUNT="${MOUNT:-/mnt/mypassport}"       # mount point
SRC="${SRC:-$MOUNT}"                    # source root once mounted
WORK="${WORK:-$HOME/drchoi_workdir}"    # workspace
STAGE="$WORK/staging"                   # normalized text staging
INV="$WORK/inventory"                   # inventories
SAMPLES="$WORK/samples"                 # sampled source files by type
OUT_FILE="${OUT_FILE:-$WORK/chunks_$(date +%Y%m%d).jsonl}"  # always .jsonl

# Sample size per extension
LIMIT_PER_TYPE="${LIMIT_PER_TYPE:-30}"

# Chunking knobs (used by embedded Python)
CHUNK_WORDS="${CHUNK_WORDS:-1000}"
OVERLAP_WORDS="${OVERLAP_WORDS:-150}"

# Extensions to process
EXTS=(pdf docx doc hwp hwpx ppt pptx)

### ───── 1) MOUNT DRIVE ─────────────────────────────────────────────────────────
echo "⏳ Mounting drive (label: $LABEL) to $MOUNT …"
sudo mkdir -p "$MOUNT"
if ! mountpoint -q "$MOUNT"; then
  DEV=$(blkid -t LABEL="$LABEL" -o device || true)
  if [[ -z "${DEV:-}" ]]; then
    echo "❌ Could not find device with label \"$LABEL\". Run: sudo blkid"
    exit 1
  fi
  sudo apt-get update -y >/dev/null
  sudo apt-get install -y ntfs-3g >/dev/null
  sudo mount -t ntfs-3g -o uid="$(id -u)",gid="$(id -g)" "$DEV" "$MOUNT" || {
    echo "ℹ️ Fixing NTFS fast-close and retrying..."
    sudo ntfsfix "$DEV"
    sudo mount -t ntfs-3g -o uid="$(id -u)",gid="$(id -g)" "$DEV" "$MOUNT"
  }
else
  echo "✅ Already mounted: $MOUNT"
fi

### ───── 2) PREP WORKSPACE & TOOLS ─────────────────────────────────────────────
echo "🗂️  Preparing workspace at $WORK"
mkdir -p "$WORK" "$INV" "$SAMPLES" "$STAGE/txt"

echo "🧰 Installing converters (first run only)…"
sudo apt-get update -y
sudo apt-get install -y \
  poppler-utils qpdf \
  libreoffice pandoc \
  parallel jq >/dev/null

# Optional HWP/HWPX support (non-fatal)
if ! command -v hwp5txt >/dev/null 2>&1; then
  sudo apt-get install -y python3-lxml python3-pip || true
  pip3 install --user hwp5 || true
fi

### ───── 3) INVENTORY ──────────────────────────────────────────────────────────
echo "📊 Inventorying extensions & directory sizes…"
find "$SRC" -type f -printf "%f\n" \
  | sed 's/.*\.//' | tr A-Z a-z | sort | uniq -c | sort -nr | head -50 \
  | tee "$INV/ext_counts.txt" >/dev/null
du -h --max-depth=2 "$SRC" 2>/dev/null | sort -h | tail -30 \
  | tee "$INV/dir_sizes.txt" >/dev/null
if ! command -v tree >/dev/null; then sudo apt-get install -y tree >/dev/null; fi
tree -L 2 "$SRC" | tee "$INV/tree_L2.txt" >/dev/null
echo "✅ Inventory saved: $INV/{ext_counts.txt,dir_sizes.txt,tree_L2.txt}"

### ───── 4) SAMPLE FILES ────────────────────────────────────────────────────────
echo "🧾 Sampling files per type (LIMIT_PER_TYPE=$LIMIT_PER_TYPE)…"
ALL_CAND="$INV/all_candidates.txt"
> "$ALL_CAND"
for ext in "${EXTS[@]}"; do
  find "$SRC" -type f -iregex ".*\.${ext}$" -print >> "$ALL_CAND"
done
UNIQ="$INV/unique_files.txt"
awk '!seen[$0]++' "$ALL_CAND" > "$UNIQ"

mkdir -p "$SAMPLES"/{pdf,docx,doc,hwp,hwpx,ppt,pptx}
for ext in "${EXTS[@]}"; do
  LST="$INV/sample_${ext}.list"
  if [[ "$LIMIT_PER_TYPE" == "all" ]]; then
    grep -iE "\.${ext}$" "$UNIQ" > "$LST"
  else
    grep -iE "\.${ext}$" "$UNIQ" | head -n "$LIMIT_PER_TYPE" > "$LST"
  fi
  while IFS= read -r src; do
    [[ -f "$src" ]] && rsync -a "$src" "$SAMPLES/$ext/" || true
  done < "$LST"
done
echo "✅ Sample buckets ready at: $SAMPLES"

### ───── 5) CONVERT TO TEXT (NO OCR) ───────────────────────────────────────────
echo "📄 Converting documents to TXT (OCR disabled)…"

# OCR block commented out for speed
#: <<'NO_OCR'
# echo "🕵️ OCR (disabled by default)…"
# find "$SAMPLES/pdf" -type f -iname "*.pdf" -print0 | \
#   xargs -0 -I{} ocrmypdf --skip-text "{}" "{}.ocr.pdf" || true
# NO_OCR

# PDF → TXT (layout preserved)
find "$SAMPLES/pdf" -type f -iname "*.pdf" -print0 | \
  xargs -0 -I{} sh -c 'pdftotext -layout "{}" "${0%.pdf}.txt"' {}

# DOCX / DOC → TXT
find "$SAMPLES/docx" -type f -iname "*.docx" -print0 | \
  xargs -0 -I{} sh -c 'pandoc -s "{}" -t plain -o "${0%.docx}.txt"' {}
find "$SAMPLES/doc" -type f -iregex ".*\.docx?$" -print0 | \
  xargs -0 -I{} soffice --headless --convert-to txt:Text "{}" --outdir "$(dirname "{}")"

# HWP → TXT (if supported)
if command -v hwp5txt >/dev/null 2>&1; then
  find "$SAMPLES/hwp" -type f -iname "*.hwp" -print0 | \
    xargs -0 -I{} sh -c 'hwp5txt "{}" > "${0%.hwp}.txt" || true' {}
fi

# HWPX → TXT
find "$SAMPLES/hwpx" -type f -iname "*.hwpx" -print0 | \
  xargs -0 -I{} sh -c 'pandoc -s "{}" -t plain -o "${0%.hwpx}.txt" || true' {}

# PPT/PPTX → PDF → TXT
find "$SAMPLES/ppt"  -type f -iname "*.ppt"  -print0 | xargs -0 -I{} soffice --headless --convert-to pdf "{}" --outdir "$(dirname "{}")"
find "$SAMPLES/pptx" -type f -iname "*.pptx" -print0 | xargs -0 -I{} soffice --headless --convert-to pdf "{}" --outdir "$(dirname "{}")"
find "$SAMPLES/ppt"* -type f -iname "*.pdf" -print0 | \
  xargs -0 -I{} sh -c 'pdftotext -layout "{}" "${0%.pdf}.txt"' {}

TXT_COUNT=$(find "$SAMPLES" -type f -iname "*.txt" | wc -l | awk '{print $1}')
echo "✅ TXT files produced: $TXT_COUNT"

### ───── 6) STAGE TEXT & ADD SOURCE HEADER ─────────────────────────────────────
echo "📦 Staging TXT with provenance headers…"
rsync -a --prune-empty-dirs --include="*/" --include="*.txt" --exclude="*" "$SAMPLES/" "$STAGE/txt/"

while IFS= read -r -d '' txt; do
  if ! head -1 "$txt" | grep -q '^\[SOURCE:'; then
    tmp="${txt}.tmp"
    rel="${txt#${STAGE}/}"
    { echo "[SOURCE:${rel}]"; cat "$txt"; } > "$tmp" && mv "$tmp" "$txt"
  fi
done < <(find "$STAGE/txt" -type f -name "*.txt" -print0)
echo "✅ Staged TXT in: $STAGE/txt"

### ───── 7) CHUNK → JSONL ──────────────────────────────────────────────────────
echo "🔪 Chunking to JSONL → $OUT_FILE"
python3 - <<PY
import os, re, json, hashlib
from pathlib import Path

TXT_DIR  = Path("$STAGE") / "txt"
OUT_PATH = Path("$OUT_FILE")
CHUNK_WORDS = int(os.getenv("CHUNK_WORDS", "$CHUNK_WORDS"))
OVERLAP     = int(os.getenv("OVERLAP_WORDS", "$OVERLAP_WORDS"))

def clean(t):
    return re.sub(r"\s+"," ", t.replace("\ufeff"," ")).strip()

def chunk_words(words, n, ov):
    i=0; L=len(words)
    while i < L:
        j=min(i+n, L)
        yield i, j, " ".join(words[i:j])
        if j == L: break
        i=max(0, j-ov)

files = list(TXT_DIR.rglob("*.txt"))
wrote = 0
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
with OUT_PATH.open("w", encoding="utf-8") as out:
    for p in files:
        raw = p.read_text(errors="ignore", encoding="utf-8")
        m = re.match(r"^\[SOURCE:(.*?)\]\s*(.*)$", raw, flags=re.S)
        source, body = (m.group(1), m.group(2)) if m else (str(p.relative_to(TXT_DIR)), raw)
        body = clean(body)
        if not body: continue
        words = body.split()
        base = hashlib.md5(str(p).encode()).hexdigest()
        idx = 0
        i = 0
        while i < len(words):
            j = min(i + CHUNK_WORDS, len(words))
            text = " ".join(words[i:j])
            rec = {
                "id": f"{base}-{idx}",
                "text": text,
                "source": source,
                "chunk_idx": idx,
                "word_range": [i, j]
            }
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            wrote += 1
            if j == len(words): break
            i = max(0, j - OVERLAP)
            idx += 1

print(f"Wrote {wrote} chunks to {OUT_PATH}")
PY

### ───── 8) SUMMARY ────────────────────────────────────────────────────────────
echo "🎉 Done."
echo "• Inventory: $INV/{ext_counts.txt,dir_sizes.txt,tree_L2.txt}"
echo "• Samples at: $SAMPLES"
echo "• Staged TXT: $STAGE/txt"
echo "• JSONL ready for vector DB: $OUT_FILE"
