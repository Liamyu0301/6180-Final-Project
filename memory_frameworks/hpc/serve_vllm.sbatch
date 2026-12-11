#!/bin/bash
#SBATCH --job-name=vllm-qa
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=vllm-%j.log

# 两种用法（脚本相同，#SBATCH 行在 bash 下只是注释）:
#   批处理:  sbatch hpc/serve_vllm.sbatch          然后 squeue -u $USER -o "%i %N %T" 查节点
#   交互式:  salloc -p gpu --gres=gpu:h200:1 --cpus-per-task=16 --mem=64G --time=08:00:00
#            进入计算节点后  bash hpc/serve_vllm.sbatch   (hostname 即节点名)
# H200 141G 单卡足够放下 27B bf16，无需张量并行

set -e

export MEMORY_WORK="/scratch/$USER/memory-bench"
export LOG_DIR="${LOG_DIR:-$MEMORY_WORK/logs/qa}"

module load miniconda3/25.9.1
source "$(conda info --base)/etc/profile.d/conda.sh"

cd "$MEMORY_WORK"
conda activate "$MEMORY_WORK/envs/vllm"
mkdir -p "$LOG_DIR"

# 与入库实验保持一致 (results/*/items 中记录的 llm_model)
MODEL_PATH=${LLM_PATH:-$MEMORY_WORK/models/qwen3.8-27b}
SERVED_NAME=${LLM_MODEL:-Qwen/Qwen3.8-27B}       # 需与本地 LLM_MODEL 一致
PORT=${LLM_PORT:-8000}
TP=${TP:-1}

echo "node: $(hostname)  port: ${PORT}  model: ${MODEL_PATH}  log: ${LOG_DIR}"

vllm serve "${MODEL_PATH}" \
    --served-model-name "${SERVED_NAME}" \
    --host 0.0.0.0 \
    --port "${PORT}" \
    --tensor-parallel-size "${TP}" \
    --max-model-len ${MAX_LEN:-65536} \
    --gpu-memory-utilization 0.90 \
    --default-chat-template-kwargs '{"enable_thinking": false}' \
    --reasoning-parser qwen3 \
    --enable-auto-tool-choice \
    --tool-call-parser qwen3_coder \
    2>&1 | tee "$LOG_DIR/vllm-$(hostname)-$(date +%Y%m%d-%H%M%S).log"
