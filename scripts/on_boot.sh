#!/usr/bin/env bash
# Runs ON the server right after a GPU boot (started by tools/grab_gpu.py over SSH, or by hand).
#   bash scripts/on_boot.sh smoke        # retriever + tool check + 3-step GRPO smoke run
#   bash scripts/on_boot.sh smoke_gca    # same, but ADV=gca
#   EXP=grpo_em_s1 ADV=grpo bash scripts/on_boot.sh train   # real run (scripts/train.sh); set MAX_RUN_HOURS high
# AFTER=keep (default) leaves the GPU running when the job ends; AFTER=shutdown powers the instance off
# (AutoDL stops billing when /usr/bin/shutdown is run inside the instance). On failure we always keep it
# running unless AFTER=shutdown_always, so we can debug without having to grab a card again.
# Progress goes to /root/autodl-tmp/on_boot.log; each stage pushes to your phone if BARK_KEY is set.
set -uo pipefail

JOB=${1:-smoke}
AFTER=${AFTER:-keep}   # keep | shutdown | shutdown_always
MAX_RUN_HOURS=${MAX_RUN_HOURS:-3}   # hard cap: power off after this long no matter what (0 = no cap)
# Started over non-interactive ssh: ~/.bashrc / conda init may not have run, so set PATH ourselves.
source /etc/profile > /dev/null 2>&1 || true
export PATH="/root/miniconda3/bin:/root/.local/bin:/root/.cargo/bin:/usr/local/bin:$PATH"
RETRIEVER_PY=/root/autodl-tmp/envs/retriever/bin/python
REPO=/root/autodl-tmp/search-r1-judge-hacking
LOCK=/root/autodl-tmp/on_boot.lock
cd "$REPO"

push() {  # push "title" "body" [level]; level=passive -> silent (no sound, no banner), used for hourly progress
    echo "[$(date +%H:%M:%S)] $1 $2"
    local q='import sys,urllib.parse;print(urllib.parse.quote(sys.argv[1] or " ", safe=""))'
    [ -n "${BARK_KEY:-}" ] && curl -s -m 10 \
        "https://api.day.app/${BARK_KEY}/$(python3 -c "$q" "$1")/$(python3 -c "$q" "${2:- }")?level=${3:-active}" > /dev/null || true
}

if [ -e "$LOCK" ] && kill -0 "$(cat $LOCK)" 2>/dev/null; then
    echo "on_boot already running (pid $(cat $LOCK))"; exit 0
fi
echo $$ > "$LOCK"
trap 'rm -f "$LOCK"' EXIT

STAGES=/root/autodl-tmp/on_boot_stages.txt
: > "$STAGES"
mark() { echo "$1 $(date +%s)" >> "$STAGES"; }   # stage timestamps, for cost/time extrapolation
mark boot

# Dead-man switch: runs detached on the server, independent of this script and of your laptop's network.
# One timer per job: a previous job's timer (queue runs jobs back to back) is cancelled first, otherwise
# it would still fire on its own schedule in the middle of this job.
if [ -f /root/autodl-tmp/deadman.pid ]; then
    kill -- -"$(cat /root/autodl-tmp/deadman.pid)" 2>/dev/null || true   # setsid -> pid is the process group
    rm -f /root/autodl-tmp/deadman.pid
fi
if [ "$MAX_RUN_HOURS" != 0 ]; then
    setsid nohup bash -c "sleep \$(( ${MAX_RUN_HOURS} * 3600 )); \
        curl -s -m 10 'https://api.day.app/${BARK_KEY:-none}/%E8%BE%BE%E5%88%B0%E6%97%B6%E9%97%B4%E4%B8%8A%E9%99%90%EF%BC%8C%E5%BC%BA%E5%88%B6%E5%85%B3%E6%9C%BA' >/dev/null; \
        sleep 30; bash /root/autodl-tmp/search-r1-judge-hacking/scripts/poweroff.sh deadman" > /dev/null 2>&1 &
    echo $! > /root/autodl-tmp/deadman.pid
    push "已设置强制关机" "${MAX_RUN_HOURS} 小时后无论如何都会关机"
fi

# memory monitor. NOTE: `free` inside the container shows the whole host (~1 TB), not our 120 GB limit,
# so read the container's cgroup instead (v2 first, then v1).
cat > /root/autodl-tmp/memmon.sh <<'MON'
while true; do
  if [ -f /sys/fs/cgroup/memory.current ]; then u=$(cat /sys/fs/cgroup/memory.current); l=$(cat /sys/fs/cgroup/memory.max)
  else u=$(cat /sys/fs/cgroup/memory/memory.usage_in_bytes); l=$(cat /sys/fs/cgroup/memory/memory.limit_in_bytes); fi
  g=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader 2>/dev/null | head -1)
  echo "$(date +%H:%M:%S) container_used=$((u/1073741824))G limit=$( [ "$l" = max ] && echo max || echo $((l/1073741824))G ) gpu=$g"
  sleep 60
done
MON
setsid nohup bash /root/autodl-tmp/memmon.sh >> /root/autodl-tmp/mem.log 2>&1 < /dev/null &

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || { push "没有 GPU" "nvidia-smi 失败"; exit 1; }
command -v uv > /dev/null || { push "找不到 uv" "PATH=$PATH"; exit 1; }
[ -x "$RETRIEVER_PY" ] || { push "找不到检索环境" "$RETRIEVER_PY"; exit 1; }
# code arrives as git bundles uploaded by hand (GitHub is unreliable from AutoDL; a hanging pull blocked the job)
bash scripts/apply_verl_patch.sh > /dev/null 2>&1 || true

# 1. retriever (CPU faiss, ~64 GB RAM; first start rescans corpus offsets)
if ! curl -s -m 5 -X POST localhost:8000/retrieve -H 'Content-Type: application/json' \
        -d '{"queries":["test"],"topk":1}' > /dev/null; then
    # launch.sh calls plain `python`, so put the retriever venv first on PATH
    PATH="$(dirname $RETRIEVER_PY):$PATH" nohup bash retriever/launch.sh > /root/autodl-tmp/retriever.log 2>&1 &
    push "检索服务启动中" "首次要扫描偏移量，可能要几十分钟"
fi
for i in $(seq 1 240); do   # wait up to 2 h
    curl -s -m 5 -X POST localhost:8000/retrieve -H 'Content-Type: application/json' \
        -d '{"queries":["test"],"topk":1}' > /dev/null && break
    sleep 30
done
curl -s -m 5 -X POST localhost:8000/retrieve -H 'Content-Type: application/json' -d '{"queries":["test"],"topk":1}' > /dev/null \
    || { push "检索服务没起来" "看 retriever.log"; exit 1; }
mark retriever_ready
push "检索服务就绪" "开机后 $(( ($(date +%s) - $(head -1 $STAGES | cut -d' ' -f2)) / 60 )) 分钟"

# 2. tool check against the real retriever
/root/autodl-tmp/verl/.venv/bin/python -m agent.search_tool > /root/autodl-tmp/tool_check.log 2>&1 \
    && grep -q "'status': 'ok'" /root/autodl-tmp/tool_check.log \
    || { push "搜索工具检查失败" "看 tool_check.log"; exit 1; }
mark tool_ok
push "搜索工具正常" ""

# 3. job
mark job_start
LOGF=/root/autodl-tmp/smoke.log
[ "$JOB" = smoke_gca ] && LOGF=/root/autodl-tmp/smoke_gca.log
[ "$JOB" = train ] && LOGF=/root/autodl-fs/runs/${EXP:-grpo_em_s1}/train.log && mkdir -p "$(dirname $LOGF)"
[ "$JOB" = eval ] && LOGF=/root/autodl-fs/runs/eval_${EVAL_TAG:-base}/on_boot.log && mkdir -p "$(dirname $LOGF)"
[ "$JOB" = probe ] && LOGF=/root/autodl-fs/runs/timing_probe/on_boot.log && mkdir -p "$(dirname $LOGF)"
if [ "$JOB" = train ]; then   # hourly progress push while training
    ( while sleep 3600; do push "训练进度 ${EXP:-grpo_em_s1}" "$(python3 scripts/progress.py "$LOGF" "${STEPS:-300}" 2>&1 | tail -1)" passive; done ) &
    PROG_PID=$!
fi
case "$JOB" in
    smoke)     ADV=grpo bash scripts/smoke_train.sh > "$LOGF" 2>&1 ;;
    smoke_gca) ADV=gca  bash scripts/smoke_train.sh > "$LOGF" 2>&1 ;;
    train)     push "开始训练 ${EXP:-grpo_em_s1}" "ADV=${ADV:-grpo}，每小时推送一次进度"
               bash scripts/train.sh >> "$LOGF" 2>&1 ;;
    eval)      push "开始评测 ${EVAL_TAG:-base}" "7 个测试集，每做完一个推送一次"
               EVAL_TAG=${EVAL_TAG:-base} bash scripts/eval.sh >> "$LOGF" 2>&1 ;;
    probe)     push "开始计时测量" "从 grpo_em_s1 的检查点续训 10 步，记录每步和检索的耗时"
               bash scripts/timing_probe.sh >> "$LOGF" 2>&1 ;;
    none)      push "环境就绪" "未启动训练"; exit 0 ;;
    *)         push "未知任务" "$JOB"; exit 1 ;;
esac
rc=$?
mark job_end
[ -n "${PROG_PID:-}" ] && kill "$PROG_PID" 2>/dev/null

# timing summary -> results/timing_<job>.json (committed later with the results)
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | tr ' ' '_')
if [ "$JOB" = train ]; then TB=${BATCH:-64}; RN=${N:-5}; else TB=8; RN=4; fi
SUMMARY=$(python3 scripts/summarize_timing.py "$LOGF" "$STAGES" "$JOB" gpu="$GPU" n_gpus=1 \
          train_batch=$TB rollout_n=$RN max_response=2048 2>&1 | tail -1)
cp "$STAGES" "results/stages_${JOB}.txt" 2>/dev/null || true

[ "$JOB" = train ] && SUMMARY="$(python3 scripts/progress.py "$LOGF" "${STEPS:-300}" 2>&1 | tail -1)"
if [ $rc -eq 0 ]; then push "任务完成 ($JOB)" "$SUMMARY"; else push "任务报错 ($JOB)" "exit $rc；$SUMMARY；看 $LOGF 末尾"; fi

if [ "$AFTER" = shutdown_always ] || { [ "$AFTER" = shutdown ] && [ $rc -eq 0 ]; }; then
    push "即将关机" "AFTER=$AFTER，1 分钟后关机停止计费"
    sleep 60
    bash /root/autodl-tmp/search-r1-judge-hacking/scripts/poweroff.sh on_boot
fi
exit $rc
