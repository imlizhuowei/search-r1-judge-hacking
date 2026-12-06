#!/usr/bin/env bash
# Fresh AutoDL account: download everything that is public, in no-GPU mode (cheap), resumable.
#   setsid nohup bash scripts/new_account_download.sh > /root/autodl-tmp/download.log 2>&1 < /dev/null &
#   tail -f /root/autodl-tmp/download.log
# Re-run it after any failure: wget -c resumes, finished files are skipped (size checked).
#
# Puts files where the rest of the repo expects them (same layout as the old account):
#   /root/autodl-fs/searchr1/e5_Flat.index      64,559,075,373 bytes  (part_aa + part_ab, as on 11-01)
#   /root/autodl-fs/searchr1/wiki-18.jsonl      14,393,579,520 bytes  (offsets are built by the retriever)
#   /root/autodl-tmp/models/Qwen2.5-3B-Instruct, /root/autodl-tmp/models/e5-base-v2
# Source: hf-mirror.com (`hf download` failed for the datasets on 11-01 with a brotli TypeError; wget works).
set -uo pipefail
M=${HF_MIRROR:-https://hf-mirror.com}
FS=/root/autodl-fs/searchr1
MODELS=/root/autodl-tmp/models
mkdir -p "$FS" "$MODELS"
say() { echo "[$(date +%H:%M:%S)] $*"; }
size() { stat -c %s "$1" 2>/dev/null || echo 0; }

fetch() {  # fetch <url> <dest> <expected bytes or 0>
    local url=$1 dest=$2 want=$3
    if [ "$want" != 0 ] && [ "$(size "$dest")" = "$want" ]; then say "ok (already there): $dest"; return 0; fi
    for try in 1 2 3 4 5; do
        say "download ($try): $url"
        wget -c -q --show-progress --progress=dot:giga -O "$dest" "$url" && break
        sleep 20
    done
    if [ "$want" != 0 ] && [ "$(size "$dest")" != "$want" ]; then
        say "SIZE MISMATCH $dest: $(size "$dest") != $want  (re-run the script to resume)"; return 1
    fi
    say "done: $dest ($(size "$dest") bytes)"
}

# 1. index (two parts, then joined)
if [ "$(size $FS/e5_Flat.index)" != 64559075373 ]; then
    fetch "$M/datasets/PeterJinGo/wiki-18-e5-index/resolve/main/part_aa" "$FS/part_aa" 42949672960 || exit 1
    fetch "$M/datasets/PeterJinGo/wiki-18-e5-index/resolve/main/part_ab" "$FS/part_ab" 21609402413 || exit 1
    say "joining index parts"
    cat "$FS/part_aa" "$FS/part_ab" > "$FS/e5_Flat.index.tmp" && mv "$FS/e5_Flat.index.tmp" "$FS/e5_Flat.index" \
        && [ "$(size $FS/e5_Flat.index)" = 64559075373 ] && rm -f "$FS/part_aa" "$FS/part_ab" \
        && say "index ok" || { say "index join FAILED"; exit 1; }
else
    say "ok (already there): $FS/e5_Flat.index"
fi

# 2. corpus
if [ "$(size $FS/wiki-18.jsonl)" != 14393579520 ]; then
    fetch "$M/datasets/PeterJinGo/wiki-18-corpus/resolve/main/wiki-18.jsonl.gz" "$FS/wiki-18.jsonl.gz" 0 || exit 1
    say "decompressing corpus"
    gzip -dc "$FS/wiki-18.jsonl.gz" > "$FS/wiki-18.jsonl.tmp"   # upstream gz ends with a broken record (LOG 11-02): ignore gzip's complaint
    mv "$FS/wiki-18.jsonl.tmp" "$FS/wiki-18.jsonl"
    say "corpus: $(size $FS/wiki-18.jsonl) bytes (expected 14393579520)"
else
    say "ok (already there): $FS/wiki-18.jsonl"
fi

# 3. models (huggingface_hub CLI against the mirror; falls back to the old huggingface-cli name)
pip install -q -U "huggingface_hub[cli]" > /dev/null 2>&1 || true
for repo in Qwen/Qwen2.5-3B-Instruct intfloat/e5-base-v2; do
    dest="$MODELS/$(basename $repo)"
    if [ -f "$dest/config.json" ] && ls "$dest"/*.safetensors > /dev/null 2>&1; then say "ok (already there): $dest"; continue; fi
    say "model: $repo"
    HF_ENDPOINT=$M hf download "$repo" --local-dir "$dest" \
        || HF_ENDPOINT=$M huggingface-cli download "$repo" --local-dir "$dest" \
        || { say "model download FAILED: $repo"; exit 1; }
done

say "ALL DONE"
df -h /root/autodl-fs /root/autodl-tmp
