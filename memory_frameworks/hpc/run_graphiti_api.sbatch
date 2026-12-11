#!/usr/bin/env bash
#SBATCH --job-name=mg-api
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=08:00:00
#SBATCH --output=/scratch/%u/memory-bench/logs/memsys/api_%j.out
#SBATCH --error=/scratch/%u/memory-bench/logs/memsys/api_%j.err
set -o pipefail

# hpc/run_graphiti_api.sbatch — 一个作业里并行跑多道题的 Graphiti：模型走 DeepSeek 接口，节点上只起向量模型和每题一个 Neo4j
# 用法: LLM_API_BASE=<接口地址> RUN_NAME=... INPUT=samples/sample.json [QIDS="a b"] [PARALLEL=29] sbatch hpc/run_graphiti_api.sbatch
# 对应文件: run_graphiti.py, run_qa.py, llm_backend.py；key 在运行时从 ~/.deepseek_key（权限 600）读取，不经过提交命令和提交环境

module load miniconda3/25.9.1
source "$(conda info --base)/etc/profile.d/conda.sh"

export MEMORY_WORK="/scratch/$USER/memory-bench"
export CODE_DIR="$MEMORY_WORK/mint-memory-sys"
export LOG_DIR="$MEMORY_WORK/logs/memsys"
BENCH_PY="$MEMORY_WORK/envs/bench/bin/python"
export INPUT="${INPUT:-samples/sample.json}"
export RUN_NAME="${RUN_NAME:?RUN_NAME is required}"
: "${LLM_API_BASE:?LLM_API_BASE is required}"
PARALLEL="${PARALLEL:-29}"
KEY_FILE="$HOME/.deepseek_key"
SCRIPT_START=$(date +%s)

[[ -r "$KEY_FILE" && "$(stat -c %a "$KEY_FILE")" == 600 ]] || { echo "$KEY_FILE missing or not mode 600"; exit 1; }

conda activate "$MEMORY_WORK/envs/vllm"
export HF_HOME="$MEMORY_WORK/cache/huggingface"
export XDG_CACHE_HOME="$MEMORY_WORK/cache"
export NO_PROXY="127.0.0.1,localhost"
export no_proxy="127.0.0.1,localhost"

# 端口段与 run_smoke.sbatch（10000-30999）错开：向量模型占第 0 个，第 i 道题的 Neo4j 占第 1+i 个
PORT_BASE=$((32000 + (SLURM_JOB_ID % 800) * 40))
export EMBED_PORT=$PORT_BASE

mkdir -p "$LOG_DIR"
exec > >(tee -a "$LOG_DIR/api_run_${SLURM_JOB_ID}.log") 2>&1
echo "job ${SLURM_JOB_ID} on $(hostname) at $(date); run=${RUN_NAME} input=${INPUT} parallel=${PARALLEL} port_base=${PORT_BASE}"

cd "$CODE_DIR"
QIDS="${QIDS:-$("$BENCH_PY" -c "import json,sys; print(' '.join(i['question_id'] for i in json.load(open(sys.argv[1]))))" "$INPUT")}"
read -ra QID_LIST <<<"$QIDS"
(( ${#QID_LIST[@]} <= 39 )) || { echo "at most 39 items per job"; exit 1; }

# ---------------- Embedding（与 Qwen 作业相同的模型与参数） ----------------
export EMBED_MODEL="Qwen/Qwen3-Embedding-0.6B"
export EMBED_API_BASE="http://127.0.0.1:$EMBED_PORT/v1"
export EMBED_DIM=1024
nohup vllm serve "$MEMORY_WORK/models/qwen3-embedding-0.6b" \
  --served-model-name "$EMBED_MODEL" --runner pooling \
  --host 127.0.0.1 --port "$EMBED_PORT" \
  --gpu-memory-utilization 0.3 --max-model-len 32768 \
  > "$LOG_DIR/api_embed_${SLURM_JOB_ID}.log" 2>&1 &
EMBED_PID=$!
trap 'kill "$EMBED_PID" 2>/dev/null' EXIT
until curl --noproxy '*' -sf "$EMBED_API_BASE/models" >/dev/null; do
  kill -0 "$EMBED_PID" 2>/dev/null || { echo "Embedding exited"; tail -100 "$LOG_DIR/api_embed_${SLURM_JOB_ID}.log"; exit 1; }
  sleep 5
done
echo "Embedding READY"

# ---------------- DeepSeek ----------------
export LLM_BACKEND=deepseek
export LLM_MODEL="${LLM_MODEL:-deepseek-flash}"
export LLM_API_BASE
export WRITE_THINKING=default THINKING_BUDGET=0
# key 只进入本作业运行中进程的环境（其他用户读不到 /proc/<pid>/environ）
OPENAI_API_KEY="$(<"$KEY_FILE")"
export OPENAI_API_KEY

JOB_END=$(date -d "$(squeue -h -j "$SLURM_JOB_ID" -o %e)" +%s)
DEADLINE=$((JOB_END - 900))
echo "deadline: $(date -d "@$DEADLINE")"

qa_done() {
  local qa="results/$RUN_NAME/graphiti-$1/qa/graphiti.jsonl"
  [[ -f "$qa" ]] && "$BENCH_PY" -c "
import json,sys
sys.exit(0 if any(r.get('question_id')==sys.argv[2] and 'error' not in r for r in map(json.loads, filter(str.strip, open(sys.argv[1])))) else 1)" "$qa" "$1"
}

run_item() {
  local qid=$1 port=$2
  local chain="${RUN_NAME}-${qid}" out="results/$RUN_NAME/graphiti-$qid"
  local dir="$MEMORY_WORK/neo4j-runs/$chain" nlog="$LOG_DIR/api_neo4j_${SLURM_JOB_ID}_${qid}.log"
  mkdir -p "$dir/data" "$dir/logs"

  APPTAINERENV_NEO4J_AUTH="neo4j/LongMem_${chain}" \
  APPTAINERENV_NEO4J_server_default__listen__address="127.0.0.1" \
  APPTAINERENV_NEO4J_server_bolt_listen__address="127.0.0.1:$port" \
  APPTAINERENV_NEO4J_server_http_enabled="false" \
  APPTAINERENV_NEO4J_server_memory_heap_initial__size="512m" \
  APPTAINERENV_NEO4J_server_memory_heap_max__size="1g" \
  APPTAINERENV_NEO4J_server_memory_pagecache_size="1g" \
  apptainer run --cleanenv --writable-tmpfs \
    --bind "$dir/data:/data" --bind "$dir/logs:/logs" \
    "$MEMORY_WORK/software/neo4j-5.26.sif" </dev/null > "$nlog" 2>&1 &
  local npid=$!
  until (echo > /dev/tcp/127.0.0.1/$port) >/dev/null 2>&1; do
    kill -0 "$npid" 2>/dev/null || { echo "[$qid] Neo4j exited"; tail -50 "$nlog"; return 1; }
    sleep 2
  done

  NEO4J_URI="bolt://127.0.0.1:$port" NEO4J_USER=neo4j NEO4J_PASSWORD="LongMem_${chain}" \
    "$BENCH_PY" run_graphiti.py --input "$INPUT" --question-ids "$qid" --path-limit 50 \
      --resume --deadline-epoch "$DEADLINE" --output "$out/graphiti/results.jsonl" \
      > "$LOG_DIR/api_item_${SLURM_JOB_ID}_${qid}.log" 2>&1
  local rc=$?
  kill -TERM "$npid" 2>/dev/null; wait "$npid" 2>/dev/null

  if [[ "$rc" -eq 0 ]]; then
    "$BENCH_PY" run_qa.py --framework graphiti --resume --max-answer-tokens 0 \
      --input "$out/graphiti/results.jsonl" --output "$out/qa/graphiti.jsonl" \
      >> "$LOG_DIR/api_item_${SLURM_JOB_ID}_${qid}.log" 2>&1
    rc=$?
  fi
  echo "$(date) [$qid] exit $rc"
}

i=0
for qid in "${QID_LIST[@]}"; do
  i=$((i + 1))
  if qa_done "$qid"; then echo "[$qid] done before"; continue; fi
  # 后台任务里有一个是向量模型
  while (( $(jobs -rp | wc -l) >= PARALLEL + 1 )); do wait -n; done
  run_item "$qid" $((PORT_BASE + i)) &
done
for p in $(jobs -rp); do [[ "$p" == "$EMBED_PID" ]] || wait "$p"; done

left=0
for qid in "${QID_LIST[@]}"; do qa_done "$qid" || { left=$((left + 1)); echo "unfinished: $qid"; }; done
echo "finished $(date) after $(( $(date +%s) - SCRIPT_START ))s; unfinished=$left (resubmit the same command to continue)"
[[ "$left" -eq 0 ]]
