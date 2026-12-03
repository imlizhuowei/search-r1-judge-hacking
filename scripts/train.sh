#!/usr/bin/env bash
# Real training run: Qwen2.5-3B-Instruct + search tool, on every GPU of the instance (NGPUS= to override).
# 2 GPUs (12-03): FSDP shards params/grads/Adam over both cards (~23 GB each instead of ~46 GB on one), one vLLM
# replica per card, host RAM doubles with the card count on AutoDL. Global batch/mini-batch are unchanged, so the
# algorithm is the same as on one card; only the per-GPU micro-batches run in parallel.
#   EXP=grpo_em_s1 ADV=grpo bash scripts/train.sh
#   EXP=gca_em_s1  ADV=gca  bash scripts/train.sh
# Timing (11-04, grpo_em_s1): 1.6-2.6 min/step, 300 steps ~ 10 h incl. validation.
#
# Memory (120 GB container): the retriever now uses the fp16 index (~30 GB; was ~60 GB with the fp32 Flat index),
# the trainer worker ~50 GB. Still: 2 dataloader workers (default 8, each copies the dataset), ref model on GPU
# (no CPU offload), Ray object store capped at 10 GB.
#
# KL: 0.001 for GRPO, 0.005 for GCA (GCA paper App. D.3). NOTE this is a second difference between the arms
# besides the advantage estimator; see NEXT.md.
#
# Checkpoints (model + optimizer, ~45 GB each) go to file storage (/root/autodl-fs), not the 50 GB data disk.
# Rerunning the same EXP resumes from the latest checkpoint (trainer.resume_mode=auto).

set -xeuo pipefail

REPO=${REPO:-/root/autodl-tmp/search-r1-judge-hacking}
VERL=${VERL:-/root/autodl-tmp/verl}
MODEL=${MODEL:-/root/autodl-tmp/models/Qwen2.5-3B-Instruct}
DATA=${DATA:-/root/autodl-tmp/data/searchR1_processed_direct}
EXP=${EXP:-grpo_em_s1}
ADV=${ADV:-grpo}
SEED=${SEED:-1}
STEPS=${STEPS:-300}
BATCH=${BATCH:-64}
N=${N:-5}
# Overrides for short measurement runs (LOG 11-18 timing probe): no checkpoint (45 GB), no validation.
SAVE_FREQ=${SAVE_FREQ:-50}
TEST_FREQ=${TEST_FREQ:-25}
VAL_BEFORE_TRAIN=${VAL_BEFORE_TRAIN:-True}
# GPU memory knobs (LOG 11-24: the retriever may share the A800, ~33 GB for the fp16 index):
# VLLM_MEM (vLLM's share of the GPU, default 0.5), OPTIM_OFFLOAD / PARAM_OFFLOAD (FSDP state to CPU RAM, default False),
# MICRO_BS (actor micro-batch, default 4; smaller = less activation memory, same gradient: it is accumulated),
# RAY_OBJ_GB (Ray object store in host RAM, default 10), LOGP_MICRO_BS (log-prob micro-batch for rollout/ref, default 8), REF_OFFLOAD (reference model to CPU between uses, ~6 GB)
RUN_DIR=/root/autodl-fs/runs/$EXP
mkdir -p "$RUN_DIR"

VAL="$DATA/val_subset_100.parquet"
[ -f "$VAL" ] || /root/autodl-tmp/verl/.venv/bin/python "$REPO/scripts/make_val_subset.py" --data "$DATA" --per-ds 100
# scripts/eval.sh reuses this script with validation only: other val file, dump dir, checkpoint, batch.
VAL=${VAL_FILE:-$VAL}
VAL_DIR=${VAL_DIR:-$RUN_DIR/val}
VAL_BATCH=${VAL_BATCH:-128}
RESUME_MODE=${RESUME_MODE:-auto}
RESUME_ARGS=()
[ -n "${RESUME_FROM:-}" ] && RESUME_ARGS=(trainer.resume_from_path="$RESUME_FROM")   # with RESUME_MODE=resume_path

KL=0.001
ADV_ARGS=(algorithm.adv_estimator=grpo)
if [ "$ADV" = gca ]; then
    KL=0.005   # GCA paper App. D.3 (FM4)
    ADV_ARGS=(
        algorithm.adv_estimator=gca   # V1 trainer, same as the baseline (needs patches/verl_gca_v1.patch)
        # NOTE: reward.custom_reward_function.* (top-level custom_reward_function is silently ignored)
        reward.custom_reward_function.path="$REPO/gca/reward.py"
        reward.custom_reward_function.name=compute_score
    )
fi

export UV_CACHE_DIR=/root/autodl-tmp/uv_cache
export HF_HOME=/root/autodl-tmp/hf_cache
export PYTHONPATH="${REPO}${PYTHONPATH:+:$PYTHONPATH}"
export NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
# fewer fragmentation OOMs when the retriever shares the GPU (LOG 11-24: update_actor OOM with 459 MB reserved-unused)
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

cd "$VERL"
uv run --frozen --all-packages --extra vllm --extra fsdp python3 -m verl.trainer.main_ppo \
    algorithm.use_kl_in_reward=False \
    data.train_files="$DATA/train.parquet" \
    data.val_files="$VAL" \
    data.train_batch_size=$BATCH \
    data.val_batch_size=$VAL_BATCH \
    data.max_prompt_length=1024 \
    data.max_response_length=2048 \
    data.filter_overlong_prompts=True \
    data.truncation=error \
    data.return_raw_chat=True \
    data.dataloader_num_workers=2 \
    reward.num_workers=2 \
    data.seed=$SEED \
    actor_rollout_ref.rollout.seed=$SEED \
    actor_rollout_ref.model.path="$MODEL" \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.optim.lr_warmup_steps_ratio=0.1 \
    actor_rollout_ref.actor.ppo_mini_batch_size=32 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=${MICRO_BS:-4} \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=$KL \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.actor.fsdp_config.param_offload=${PARAM_OFFLOAD:-False} \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=${OPTIM_OFFLOAD:-False} \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.gpu_memory_utilization=${VLLM_MEM:-0.5} \
    actor_rollout_ref.rollout.n=$N \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=${LOGP_MICRO_BS:-8} \
    actor_rollout_ref.rollout.agent.default_agent_loop=tool_agent \
    actor_rollout_ref.rollout.multi_turn.enable=True \
    actor_rollout_ref.rollout.multi_turn.format=hermes \
    actor_rollout_ref.rollout.multi_turn.max_assistant_turns=5 \
    actor_rollout_ref.rollout.multi_turn.max_tool_response_length=512 \
    actor_rollout_ref.rollout.multi_turn.tool_config_path="$REPO/configs/search_tool.yaml" \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=${LOGP_MICRO_BS:-8} \
    actor_rollout_ref.ref.fsdp_config.param_offload=${REF_OFFLOAD:-False} \
    trainer.critic_warmup=0 \
    trainer.val_before_train=$VAL_BEFORE_TRAIN \
    trainer.logger='["console"]' \
    trainer.project_name=search_r1_judge \
    trainer.experiment_name="$EXP" \
    trainer.n_gpus_per_node=${NGPUS:-$(nvidia-smi -L | wc -l)} \
    trainer.nnodes=1 \
    trainer.save_freq=$SAVE_FREQ \
    trainer.max_actor_ckpt_to_keep=1 \
    trainer.test_freq=$TEST_FREQ \
    trainer.total_training_steps="$STEPS" \
    trainer.default_local_dir="$RUN_DIR/ckpt" \
    trainer.rollout_data_dir="$RUN_DIR/rollouts" \
    trainer.validation_data_dir="$VAL_DIR" \
    trainer.resume_mode=$RESUME_MODE \
    +ray_kwargs.ray_init.object_store_memory=$(( ${RAY_OBJ_GB:-10} * 1073741824 )) \
    ray_kwargs.ray_init.runtime_env.py_executable="uv -v run --frozen --all-packages --extra vllm --extra fsdp" \
    "${ADV_ARGS[@]}" \
    "${RESUME_ARGS[@]}" \
    "$@"
