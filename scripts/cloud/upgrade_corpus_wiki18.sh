#!/usr/bin/env bash
# Upgrade the local BM25 index by merging our 137k supporting_corpus.jsonl with
# Wikipedia 2018 (wiki18_100w) to lift Bamboogle OOD evidence coverage from 16.8% -> 70%+.
#
# Memory & Disk Budget (4xA100 64GB RAM / 250GB /data disk):
#   - Download: ~5.2GB gzipped (wiki18_100w.jsonl.gz via HF-mirror / aria2c -x 16)
#   - Optional cap: MAX_WIKI_DOCS (default: 2000000 for ~4GB DB built in ~15s;
#     set MAX_WIKI_DOCS=0 to index all 21M passages -> ~28GB DB, ~3-5 min build).
set -euo pipefail

REPO_DIR="${REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
SUPPORTING_JSONL="${SUPPORTING_JSONL:-/data/datasets/processed/supporting_corpus.jsonl}"
RAW_DIR="${RAW_DIR:-/data/corpus_raw}"
OUT_DB="${OUT_DB:-/data/indexes/wiki_full_bm25.db}"
MAX_WIKI_DOCS="${MAX_WIKI_DOCS:-2000000}"

mkdir -p "${RAW_DIR}" /data/indexes /data/logs

WIKI_JSONL="${RAW_DIR}/wiki18_100w.jsonl"
WIKI_GZ="${RAW_DIR}/wiki18_100w.jsonl.gz"

echo "=== [1/3] Acquiring wiki18_100w corpus (HF_ENDPOINT=${HF_ENDPOINT}) ==="
if [[ ! -f "${WIKI_JSONL}" ]]; then
    if [[ ! -f "${WIKI_GZ}" ]]; then
        # Try PeterJinGo/wiki-18-corpus (Search-R1 standard wiki18_100w.jsonl.gz)
        URL="${WIKI_URL:-${HF_ENDPOINT}/datasets/PeterJinGo/wiki-18-corpus/resolve/main/wiki-18.jsonl.gz}"
        echo "Downloading ${URL} with aria2c -x 16 ..."
        aria2c -x 16 -s 16 -k 10M --continue=true --max-tries=5 \
            -d "${RAW_DIR}" -o "wiki18_100w.jsonl.gz" "${URL}"
    fi
    echo "Decompressing ${WIKI_GZ} -> ${WIKI_JSONL} ..."
    if [[ "${MAX_WIKI_DOCS}" -gt 0 ]]; then
        echo "  (streaming first ${MAX_WIKI_DOCS} lines to save disk & build time)"
        gzip -dc "${WIKI_GZ}" | head -n "${MAX_WIKI_DOCS}" > "${WIKI_JSONL}"
    else
        gzip -dc "${WIKI_GZ}" > "${WIKI_JSONL}"
    fi
fi

echo "=== [2/3] Streaming O(N) SQLite FTS5 Build -> ${OUT_DB} ==="
MAX_ARGS=()
if [[ "${MAX_WIKI_DOCS}" -gt 0 ]]; then
    MAX_ARGS=(--max-docs "${MAX_WIKI_DOCS}")
fi

PYTHONPATH="${REPO_DIR}/src" python3 "${REPO_DIR}/scripts/prepare_wiki_corpus.py" \
    --extra-jsonl "${SUPPORTING_JSONL}" \
    --input "${WIKI_JSONL}" \
    --format jsonl \
    --primary-id-prefix "wiki18_" \
    --output "${OUT_DB}" \
    --batch-size 10000 \
    --cache-mb 1024 \
    --overwrite \
    "${MAX_ARGS[@]}"

echo "=== [3/3] Restarting BM25 HTTP Server on ${OUT_DB} ==="
pkill -f "deepresearch_rl.retrieval.server" || true
sleep 1
nohup env PYTHONPATH="${REPO_DIR}/src" python3 -m deepresearch_rl.retrieval.server \
    --db "${OUT_DB}" \
    --host 127.0.0.1 --port 8080 \
    --cache-mb 1024 --mmap-mb 0 \
    > /data/logs/bm25_server.log 2>&1 &

for i in $(seq 1 30); do
    if python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/health', timeout=2)" 2>/dev/null; then
        echo "✅ Upgraded BM25 server live on port 8080 with ${OUT_DB}!"
        python3 -c "import urllib.request; print(urllib.request.urlopen('http://127.0.0.1:8080/health', timeout=2).read().decode())"
        exit 0
    fi
    sleep 1
done
echo "❌ Upgraded BM25 server failed to start; check /data/logs/bm25_server.log" >&2
exit 1
