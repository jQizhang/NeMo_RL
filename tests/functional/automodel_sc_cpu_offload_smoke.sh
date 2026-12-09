#!/bin/bash
# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Four-GPU end-to-end AutoModel SC CPU-offload smoke (2 training GPUs + 2
# rollout GPUs, since AutoModel FSDP2 CPU offload requires world_size >= 2).
# Covers full-batch checkpoint/resume + refit, and streaming accumulation +
# optimizer step + refit under policy.automodel_cfg.cpu_offload=true.
set -euo pipefail
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
PROJECT_ROOT=$(realpath "$SCRIPT_DIR/../..")
if [[ -z "${EXP_DIR:-}" ]]; then
    EXP_DIR=$SCRIPT_DIR/$(basename "$0" .sh)
    rm -rf "$EXP_DIR"
fi
mkdir -p "$EXP_DIR"
EXP_DIR=$(realpath "$EXP_DIR")
CKPT_DIR=$EXP_DIR/ckpts
if [[ -e "$CKPT_DIR" ]]; then
    echo "FAIL: use a fresh EXP_DIR; checkpoint directory already exists: $CKPT_DIR"
    exit 1
fi
export PYTHONPATH=${PROJECT_ROOT}:${PYTHONPATH:-}
cd "$PROJECT_ROOT"

COMMON_ARGS=(
    uv run --group test coverage run -a --data-file="$PROJECT_ROOT/tests/.coverage"
    --source="$PROJECT_ROOT/nemo_rl" examples/run_grpo_single_controller.py
    --config examples/configs/grpo_math_1B_automodel_single_controller.yaml
    cluster.gpus_per_node=4
    policy.generation.colocated.resources.gpus_per_node=2
    policy.automodel_cfg.cpu_offload=true
    grpo.num_prompts_per_step=2
    grpo.num_generations_per_prompt=4
    grpo.seq_logprob_error_threshold=1000
    policy.train_micro_batch_size=1
    policy.max_total_sequence_length=1024
    policy.generation.max_new_tokens=512
    policy.generation.vllm_cfg.enforce_eager=true
    data.max_input_seq_length=512
    logger.monitor_gpus=false
)

# 1. Full-batch CPU offload: save at step 1, resume through step 2.
FULL_BATCH_CMD=(
    "${COMMON_ARGS[@]}"
    grpo.max_num_steps=2
    checkpointing.enabled=true
    checkpointing.checkpoint_dir="$CKPT_DIR"
    checkpointing.save_period=1
)

"${FULL_BATCH_CMD[@]}" "$@" checkpointing.checkpoint_must_save_by=00:00:00:01 \
    logger.log_dir="$EXP_DIR/logs/full_batch_run1" 2>&1 | tee "$EXP_DIR/full_batch_run1.log"
grep -q "Timeout has been reached, stopping training early" "$EXP_DIR/full_batch_run1.log"

check_checkpoint() {
    local step=$1
    local artifact
    for artifact in training_info.json config.yaml policy/weights policy/optimizer \
        train_dataloader.pt replay_buffer_metadata.pt data_plane; do
        test -e "$CKPT_DIR/step_$step/$artifact" || {
            echo "FAIL: missing step_$step/$artifact"; return 1;
        }
    done
    grep -q "\"current_step\": $step" "$CKPT_DIR/step_$step/training_info.json"
    if compgen -G "$CKPT_DIR/tmp_step_*" > /dev/null; then
        echo "FAIL: checkpoint finalization left tmp_step_*"; return 1
    fi
}
check_checkpoint 1

"${FULL_BATCH_CMD[@]}" "$@" checkpointing.checkpoint_must_save_by=null \
    logger.log_dir="$EXP_DIR/logs/full_batch_run2" 2>&1 | tee "$EXP_DIR/full_batch_run2.log"
grep -q "Restoring dataloader state from checkpoint" "$EXP_DIR/full_batch_run2.log"
check_checkpoint 2

for run in 1 2; do
    expected_steps='{"1"}'
    if [[ $run == 2 ]]; then expected_steps='{"2"}'; fi
    uv run tests/json_dump_tb_logs.py "$EXP_DIR/logs/full_batch_run$run" \
        --output_path "$EXP_DIR/full_batch_metrics$run.json" \
        --error-on-conflicts --allow-conflicts-prefix rollout/
    uv run tests/check_metrics.py "$EXP_DIR/full_batch_metrics$run.json" \
        "set(data[\"train/loss\"]) == $expected_steps" \
        'all_finite(data["train/loss"])' \
        'all_finite(data["train/grad_norm"])' \
        'all_finite(data["train/gen_kl_error"])' \
        'max(data["train/gen_kl_error"]) < 0.002'
done

# 2. Streaming CPU offload: cap each dispatch at 1 group so 2 groups stream as 1+1.
"${COMMON_ARGS[@]}" "$@" \
    grpo.max_num_steps=2 \
    async_rl.min_groups_for_streaming_train=1 \
    +async_rl.max_groups_for_streaming_train=1 \
    checkpointing.enabled=false \
    logger.log_dir="$EXP_DIR/logs/streaming" 2>&1 | tee "$EXP_DIR/streaming.log"

uv run tests/json_dump_tb_logs.py "$EXP_DIR/logs/streaming" \
    --output_path "$EXP_DIR/streaming_metrics.json" \
    --error-on-conflicts --allow-conflicts-prefix rollout/
uv run tests/check_metrics.py "$EXP_DIR/streaming_metrics.json" \
    'set(data["train/policy_train_dispatches"]) == {"1", "2"}' \
    'sorted(data["train/policy_train_dispatches"].values()) == [2, 2]' \
    'all_finite(data["train/loss"])' \
    'all_finite(data["train/grad_norm"])' \
    'all_finite(data["train/gen_kl_error"])' \
    'max(data["train/gen_kl_error"]) < 0.002'

echo "PASS: AutoModel SC CPU offload full-batch + streaming ($EXP_DIR)"
