#!/usr/bin/env bash
#SBATCH --job-name=memsys
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=/scratch/%u/memory-bench/logs/memsys/slurm_%j.out
#SBATCH --error=/scratch/%u/memory-bench/logs/memsys/slurm_%j.err
set -o pipefail

# hpc/run_smoke.sbatch — 在一个 GPU 节点上起 Qwen3.8-27B、向量模型（graphiti 阶段另起 Neo4j），跑一个阶段并生成答案
# 用法: STAGE=langmem|graphiti QID=<question_id> INPUT=... sbatch hpc/run_smoke.sbatch   （一题一个作业；graphiti 超时自动续跑）
# 对应文件: run_langmem.py, run_graphiti.py, run_qa.py, llm_backend.py；vLLM 参数沿用 run_memory_bench_smoke.sh

module load miniconda3/25.9.1
source "$(conda info --base)/etc/profile.d/conda.sh"

export MEMORY_WORK="/scratch/$USER/memory-bench"
export CODE_DIR="$MEMORY_WORK/mint-memory-sys"
export LOG_DIR="$MEMORY_WORK/logs/memsys"
BENCH_PY="$MEMORY_WORK/envs/bench/bin/python"
export STAGE="${STAGE:?STAGE must be langmem or graphiti}"
export QID="${QID:?QID is required}"
export INPUT="${INPUT:-samples/sample.json}"
export RUN_NAME="${RUN_NAME:-official-$(basename "$INPUT" .json)}"
export CHAIN_LEFT="${CHAIN_LEFT:-4}"
SCRIPT_START=$(date +%s)

conda activate "$MEMORY_WORK/envs/vllm"
export CONDA_PKGS_DIRS="$MEMORY_WORK/conda-pkgs"
export PIP_CACHE_DIR="$MEMORY_WORK/cache/pip"
export UV_CACHE_DIR="$MEMORY_WORK/cache/uv"
export HF_HOME="$MEMORY_WORK/cache/huggingface"
export XDG_CACHE_HOME="$MEMORY_WORK/cache"
export NO_PROXY="127.0.0.1,localhost"
export no_proxy="127.0.0.1,localhost"

# 同一节点会同时跑多个作业，端口按作业编号错开（vLLM 允许同用户复用端口，写死端口会让作业连到别的作业的服务）
PORT_BASE=$((10000 + (SLURM_JOB_ID % 7000) * 3))
export LLM_PORT=$PORT_BASE
export EMBED_PORT=$((PORT_BASE + 1))
export NEO4J_PORT=$((PORT_BASE + 2))

mkdir -p "$LOG_DIR" "$MEMORY_WORK/tmp"
RUN_LOG="$LOG_DIR/run_all_${SLURM_JOB_ID}.log"
exec > >(tee -a "$RUN_LOG") 2>&1

: "${SLURM_JOB_ID:?SLURM_JOB_ID is not set}"
echo "job ${SLURM_JOB_ID} on $(hostname) at $(date); stage=${STAGE} qid=${QID} input=${INPUT} run=${RUN_NAME} chain_left=${CHAIN_LEFT} ports=${LLM_PORT},${EMBED_PORT},${NEO4J_PORT}"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv

case "$STAGE" in
  langmem|graphiti) ;;
  *) echo "STAGE must be langmem or graphiti"; exit 1 ;;
esac

# ---------------- Neo4j（仅 graphiti；数据目录按运行名+题号固定，续跑的作业接着用同一份图） ----------------
if [[ "$STAGE" == graphiti ]]; then
  CHAIN_ID="${RUN_NAME}-${QID}"
  export NEO4J_JOB_DIR="$MEMORY_WORK/neo4j-runs/$CHAIN_ID"
  mkdir -p "$NEO4J_JOB_DIR/data" "$NEO4J_JOB_DIR/logs"
  export NEO4J_URI="bolt://127.0.0.1:$NEO4J_PORT"
  export NEO4J_USER="neo4j"
  export NEO4J_PASSWORD="LongMem_${CHAIN_ID}"
  export APPTAINERENV_NEO4J_AUTH="neo4j/$NEO4J_PASSWORD"
  export APPTAINERENV_NEO4J_server_default__listen__address="127.0.0.1"
  export APPTAINERENV_NEO4J_server_bolt_listen__address="127.0.0.1:$NEO4J_PORT"
  export APPTAINERENV_NEO4J_server_http_enabled="false"
  export APPTAINERENV_NEO4J_server_memory_heap_initial__size="1g"
  export APPTAINERENV_NEO4J_server_memory_heap_max__size="4g"
  export APPTAINERENV_NEO4J_server_memory_pagecache_size="4g"

  nohup apptainer run --cleanenv --writable-tmpfs \
    --bind "$NEO4J_JOB_DIR/data:/data" --bind "$NEO4J_JOB_DIR/logs:/logs" \
    "$MEMORY_WORK/software/neo4j-5.26.sif" </dev/null \
    > "$LOG_DIR/neo4j_${SLURM_JOB_ID}.log" 2>&1 &
  NEO4J_PID=$!
  # 作业结束时正常关闭 Neo4j，下一个作业接着用这份数据
  trap 'kill -TERM "$NEO4J_PID" 2>/dev/null; wait "$NEO4J_PID" 2>/dev/null' EXIT
  until (echo > /dev/tcp/127.0.0.1/$NEO4J_PORT) >/dev/null 2>&1; do
    kill -0 "$NEO4J_PID" 2>/dev/null || { echo "Neo4j exited"; tail -100 "$LOG_DIR/neo4j_${SLURM_JOB_ID}.log"; exit 1; }
    sleep 2
  done
  echo "Neo4j READY ($NEO4J_JOB_DIR)"
fi

# ---------------- Qwen3.8-27B ----------------
# Graphiti 单次请求最多约 41.9k prompt + 输出预算（16384 + 思考上限 8192），故 max-model-len 81920
# 服务端不设思考默认值（模板默认开启）；Graphiti 排序请求自己关闭思考；thinking_token_budget 不支持 V2 runner
export VLLM_USE_V2_MODEL_RUNNER=0
export LLM_MODEL="Qwen/Qwen3.8-27B"
export LLM_PATH="$MEMORY_WORK/models/qwen3.8-27b"
export LLM_API_BASE="http://127.0.0.1:$LLM_PORT/v1"
export LLM_MAX_SEQS=8

nohup vllm serve "$LLM_PATH" \
  --served-model-name "$LLM_MODEL" \
  --host 127.0.0.1 --port "$LLM_PORT" \
  --tensor-parallel-size 1 \
  --gpu-memory-utilization 0.68 \
  --max-model-len 81920 \
  --max-num-seqs "$LLM_MAX_SEQS" \
  --reasoning-parser qwen3 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder \
  > "$LOG_DIR/qwen_${SLURM_JOB_ID}.log" 2>&1 &
LLM_PID=$!
until curl --noproxy '*' -sf "$LLM_API_BASE/models" >/dev/null; do
  kill -0 "$LLM_PID" 2>/dev/null || { echo "Qwen exited"; tail -100 "$LOG_DIR/qwen_${SLURM_JOB_ID}.log"; exit 1; }
  sleep 10
done
echo "Qwen READY"

# ---------------- Embedding ----------------
export EMBED_MODEL="Qwen/Qwen3-Embedding-0.6B"
export EMBED_PATH="$MEMORY_WORK/models/qwen3-embedding-0.6b"
export EMBED_API_BASE="http://127.0.0.1:$EMBED_PORT/v1"
export EMBED_DIM=1024

nohup vllm serve "$EMBED_PATH" \
  --served-model-name "$EMBED_MODEL" \
  --runner pooling \
  --host 127.0.0.1 --port "$EMBED_PORT" \
  --gpu-memory-utilization 0.08 \
  --max-model-len 32768 \
  > "$LOG_DIR/embed_${SLURM_JOB_ID}.log" 2>&1 &
EMBED_PID=$!
until curl --noproxy '*' -sf "$EMBED_API_BASE/models" >/dev/null; do
  kill -0 "$EMBED_PID" 2>/dev/null || { echo "Embedding exited"; tail -100 "$LOG_DIR/embed_${SLURM_JOB_ID}.log"; exit 1; }
  sleep 5
done
echo "Embedding READY"

# ---------------- Benchmarks ----------------
export OPENAI_API_KEY="EMPTY"
export LLM_BACKEND=vllm
export GRAPHITI_MAX_COROUTINES="$LLM_MAX_SEQS"
# 写入与答题都用模型默认的思考（开启），思考上限 8192；框架给的 max_tokens 另加这 8192
export WRITE_THINKING=default THINKING_BUDGET=8192
echo "WRITE_THINKING=$WRITE_THINKING THINKING_BUDGET=$THINKING_BUDGET"

cd "$CODE_DIR"

if [[ "$STAGE" == langmem ]]; then
  OUT="results/$RUN_NAME/langmem-$QID"
  "$BENCH_PY" run_langmem.py --input "$INPUT" --question-ids "$QID" --resume \
    --output "$OUT/langmem/results.jsonl"
  RC=$?
  echo "LangMem exit code: $RC"
else
  OUT="results/$RUN_NAME/graphiti-$QID"
  # 截止时间 = 作业结束时刻前 15 分钟（留给检索、保存与生成答案）；TEST_DEADLINE_SECONDS 只用于测试续跑
  JOB_END=$(date -d "$(squeue -h -j "$SLURM_JOB_ID" -o %e)" +%s)
  DEADLINE=$((JOB_END - 900))
  if [[ -n "${TEST_DEADLINE_SECONDS:-}" ]]; then
    DEADLINE=$(( $(date +%s) + TEST_DEADLINE_SECONDS ))
  fi
  echo "graphiti deadline: $(date -d "@$DEADLINE")"

  "$BENCH_PY" run_graphiti.py --input "$INPUT" --question-ids "$QID" --path-limit 50 \
    --resume --deadline-epoch "$DEADLINE" --output "$OUT/graphiti/results.jsonl"
  RC=$?
  echo "Graphiti exit code: $RC"

  if [[ "$RC" -eq 3 ]]; then
    if [[ "$CHAIN_LEFT" -gt 0 ]]; then
      NEXT=$(sbatch --parsable --job-name="$SLURM_JOB_NAME" \
        --export=ALL,CHAIN_LEFT=$((CHAIN_LEFT - 1)),TEST_DEADLINE_SECONDS= \
        "$CODE_DIR/hpc/run_smoke.sbatch")
      echo "paused before the deadline; continuation job $NEXT submitted"
    else
      echo "paused before the deadline, but CHAIN_LEFT is 0; resubmit by hand to continue"
    fi
    exit 3
  fi
fi

# 只生成答案；判分最后在 Mac 上用 --judge-only 单独跑
FW="$STAGE"
if [[ "$RC" -eq 0 ]]; then
  "$BENCH_PY" run_qa.py --framework "$FW" --resume \
    --input "$OUT/$FW/results.jsonl" --output "$OUT/qa/${FW}.jsonl"
  echo "QA $FW exit code: $?"
fi

echo "finished $(date) after $(( $(date +%s) - SCRIPT_START ))s; $STAGE exit code $RC; results in $CODE_DIR/$OUT"
[[ "$RC" -eq 0 ]]
