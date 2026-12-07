#!/usr/bin/env bash
# Fresh AutoDL account: build the two environments. Works in no-GPU mode (cheap); only the check at the
# end that needs a GPU is skipped there. Safe to re-run: finished steps are detected and skipped.
#   Upload first to /root/autodl-tmp/: verl_8e48d72.bundle and searchr1_results_1206.tgz
#   setsid nohup bash scripts/new_account_setup.sh > /root/autodl-tmp/setup.log 2>&1 < /dev/null &
#   tail -f /root/autodl-tmp/setup.log
#
# Same layout as the old account (LOG 11-02):
#   /root/autodl-tmp/envs/retriever   venv: torch 2.6.0, faiss-cpu, transformers 5.x, fastapi (retriever/)
#   /root/autodl-tmp/verl             verl 8e48d72 + `uv sync --frozen --extra vllm --extra fsdp` (torch cu130, vllm)
#   /root/autodl-tmp/data/searchR1_processed_direct   processed train/test parquet (from the results tgz)
# Old-account pitfalls handled here: conda mirror 403 -> plain venv; transformers >= 5 needs torch >= 2.6;
# uv cache on the data disk (system disk is 30 GB); no GitHub (verl comes as a bundle); stale uv lock -> pkill.
set -uo pipefail
REPO=/root/autodl-tmp/search-r1-judge-hacking
T=/root/autodl-tmp
export PATH="/root/miniconda3/bin:/root/.local/bin:/usr/local/bin:$PATH"
PIPIDX=${PIPIDX:-https://mirrors.aliyun.com/pypi/simple}
say() { echo "[$(date +%H:%M:%S)] $*"; }
fail() { say "FAILED: $*"; exit 1; }
PY=$(command -v python3.12 || command -v python)
say "base python: $PY ($($PY --version 2>&1))"

# 1. retriever venv
R=$T/envs/retriever
if $R/bin/python -c "import torch, faiss, transformers, fastapi, uvicorn, datasets" 2>/dev/null; then
    say "retriever venv ok"
else
    say "building retriever venv"
    [ -x $R/bin/python ] || $PY -m venv $R || fail "venv"
    $R/bin/pip install -q -i $PIPIDX -U pip
    $R/bin/pip install -i $PIPIDX --progress-bar off torch==2.6.0 faiss-cpu==1.15.1 transformers==5.22.1 \
            datasets fastapi uvicorn pydantic tqdm numpy requests \
        || { say "pinned install failed, retrying with torch==2.6.0 only pinned"
             $R/bin/pip install -i $PIPIDX --progress-bar off torch==2.6.0 faiss-cpu "transformers>=4.50" \
                 datasets fastapi uvicorn pydantic tqdm numpy requests || fail "retriever pip install"; }
    $R/bin/python -c "import torch, faiss, transformers; print('retriever venv: torch', torch.__version__, 'faiss', faiss.__version__, 'transformers', transformers.__version__)" \
        || fail "retriever imports"
fi

# 2. verl source (bundle, not GitHub)
if [ -f $T/verl/uv.lock ]; then
    say "verl source ok ($(cd $T/verl && git log --oneline -1))"
else
    [ -f $T/verl_8e48d72.bundle ] || fail "upload verl_8e48d72.bundle to $T first"
    git clone -q $T/verl_8e48d72.bundle $T/verl || fail "clone verl bundle"
    say "verl source: $(cd $T/verl && git log --oneline -1)"
fi

# 3. uv
command -v uv > /dev/null || pip install -q -i $PIPIDX uv || fail "install uv"
say "uv: $(uv --version)"

# 4. verl environment (the long step: torch cu130 from download.pytorch.org + vllm + flash libs, several GB)
cd $T/verl
export UV_CACHE_DIR=$T/uv_cache UV_PYTHON=$PY UV_HTTP_TIMEOUT=600 UV_CONCURRENT_DOWNLOADS=8
if .venv/bin/python -c "import torch, vllm, verl" 2>/dev/null; then
    say "verl venv ok"
else
    pkill -9 -x uv 2>/dev/null; sleep 1   # stale lock from an interrupted run
    for try in 1 2 3; do
        say "uv sync (try $try) — can take 30 min to 2 h, mostly downloads"
        uv sync --frozen --all-packages --extra vllm --extra fsdp && break
        sleep 30
    done
    .venv/bin/python -c "import torch, vllm, verl; print('verl venv: torch', torch.__version__, 'cuda', torch.version.cuda, 'vllm', vllm.__version__)" \
        || fail "verl venv imports (re-run this script to resume the downloads)"
fi

# 5. our patches to verl
bash $REPO/scripts/apply_verl_patch.sh || fail "verl patches"

# 6. processed data, old eval dumps and results from the archive downloaded on 12-06
if [ -f $T/data/searchR1_processed_direct/train.parquet ]; then
    say "processed data ok"
else
    [ -f $T/searchr1_results_1206.tgz ] || fail "upload searchr1_results_1206.tgz to $T first"
    tar xzf $T/searchr1_results_1206.tgz -C / root/autodl-tmp/data root/autodl-fs/runs || fail "untar data/runs"
    tar xzf $T/searchr1_results_1206.tgz -C $REPO results || fail "untar results"
    say "processed data: $(ls $T/data/searchR1_processed_direct | tr '\n' ' ')"
fi

# 7. what can be checked without a GPU
cd $REPO
$T/verl/.venv/bin/python -m pytest -q tests 2>&1 | tail -3
ls -l /root/autodl-fs/searchr1/e5_Flat.index /root/autodl-fs/searchr1/wiki-18.jsonl $T/models
if nvidia-smi -L > /dev/null 2>&1; then
    say "GPU present: next step is the 2-GPU check (scripts/gpu_retriever_check.sh)"
else
    say "no GPU (no-GPU mode): environments are ready; the GPU check comes on the next GPU boot"
fi
df -h $T /root/autodl-fs
say "SETUP DONE"
