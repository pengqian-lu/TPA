#!/bin/bash

# ================= Config =================
# RagTruth model list.
RAG_MODELS=("7b" "8b" "13b" "mistral-7B-instruct")

# Dolly model list.
DOLLY_MODELS=("7b" "8b" "13b")

# Feature modes (ablation study).
MODES=("mean" "mean_std")

# Python script names.
SCRIPT_RAG="3_detect_ragtruth-nopostag.py"
SCRIPT_DOLLY="3_detect_dolly-nopostag.py"

# Log directory.
mkdir -p ./logs

# ================= Build task list =================
declare -a task_cmds
declare -a task_logs

# 1. RagTruth tasks.
for model in "${RAG_MODELS[@]}"; do
    for mode in "${MODES[@]}"; do
        cmd="python ${SCRIPT_RAG} --model_name ${model} --feature_mode ${mode}"
        log="./logs/ragtruth_${model}_${mode}.log"

        task_cmds+=("$cmd")
        task_logs+=("$log")
    done
done

# 2. Dolly tasks.
for model in "${DOLLY_MODELS[@]}"; do
    for mode in "${MODES[@]}"; do
        # Dolly uses --model, not --model_name.
        cmd="python ${SCRIPT_DOLLY} --model ${model} --feature_mode ${mode}"
        log="./logs/dolly_${model}_${mode}.log"

        task_cmds+=("$cmd")
        task_logs+=("$log")
    done
done

# ================= Run =================
total_tasks=${#task_cmds[@]}
echo "Total tasks to run: ${total_tasks}"
echo "Logs will be written under ./logs/"
echo "----------------------------------------"

for (( i=0; i<total_tasks; i++ )); do

    # Round-robin across 3 GPUs (0, 1, 2).
    gpu_id=$((i % 3))

    cmd="${task_cmds[$i]}"
    log="${task_logs[$i]}"

    echo "[Task $((i+1))/${total_tasks}] GPU ${gpu_id}: ${cmd}"

    # Launch in the background, pin to a GPU, redirect output to the log.
    CUDA_VISIBLE_DEVICES=${gpu_id} nohup ${cmd} > "${log}" 2>&1 &

    # Once all three GPUs are busy, wait for them to finish before starting
    # the next batch.
    if (( (i + 1) % 3 == 0 )); then
        echo "Waiting for current group (GPUs 0,1,2) to finish..."
        wait
        echo "Group complete. Starting the next group..."
        echo "----------------------------------------"
    fi

done

# Wait for any trailing tasks (if total is not a multiple of 3).
wait

echo "All tasks complete."
