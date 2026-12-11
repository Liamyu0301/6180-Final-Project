#!/usr/bin/env bash
#SBATCH --job-name=memsys-dispatch
#SBATCH --partition=short
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=2-00:00:00
#SBATCH --output=/scratch/%u/memory-bench/logs/memsys/dispatch_%j.out
#SBATCH --error=/scratch/%u/memory-bench/logs/memsys/dispatch_%j.err

# hpc/dispatch.sbatch — 把 INPUT 里每道题的 langmem / graphiti 各作为一个任务，每个框架同一时间只有一个作业（共占 2 块 GPU），逐题提交 run_smoke.sbatch
# 用法: RUN_NAME=... INPUT=samples/sample.json [STAGES="graphiti langmem"] sbatch hpc/dispatch.sbatch
# 对应文件: hpc/run_smoke.sbatch（每个任务的作业）；完成标志是 results/<RUN_NAME>/<stage>-<qid>/qa/<stage>.jsonl 里该题没有 error

MEMORY_WORK="/scratch/$USER/memory-bench"
CODE_DIR="$MEMORY_WORK/mint-memory-sys"
BENCH_PY="$MEMORY_WORK/envs/bench/bin/python"
INPUT="${INPUT:-samples/sample.json}"
RUN_NAME="${RUN_NAME:?RUN_NAME is required}"
STAGES="${STAGES:-graphiti langmem}"
GRAPHITI_TIME="${GRAPHITI_TIME:-08:00:00}"
LANGMEM_TIME="${LANGMEM_TIME:-06:00:00}"
# 一个任务最多提交几次（Graphiti 没写完会续跑）
MAX_TRIES_GRAPHITI="${MAX_TRIES_GRAPHITI:-4}"
MAX_TRIES_LANGMEM="${MAX_TRIES_LANGMEM:-2}"
STATE_DIR="$CODE_DIR/results/$RUN_NAME/dispatch"
mkdir -p "$STATE_DIR"
cd "$CODE_DIR"

QIDS=$("$BENCH_PY" -c "import json,sys; print(' '.join(i['question_id'] for i in json.load(open(sys.argv[1]))))" "$INPUT")
TASKS=()
for qid in $QIDS; do for stage in $STAGES; do TASKS+=("$stage:$qid"); done; done
echo "$(date) dispatch run=$RUN_NAME stages=[$STAGES] tasks=${#TASKS[@]} graphiti_time=$GRAPHITI_TIME langmem_time=$LANGMEM_TIME"

task_done() {
  local stage=$1 qid=$2
  local qa="results/$RUN_NAME/$stage-$qid/qa/$stage.jsonl"
  [[ -f "$qa" ]] && "$BENCH_PY" -c "
import json,sys
ok=any(r.get('question_id')==sys.argv[2] and 'error' not in r for r in map(json.loads, filter(str.strip, open(sys.argv[1]))))
sys.exit(0 if ok else 1)" "$qa" "$qid"
}

while true; do
  QUEUE=$(squeue -u "$USER" -h -o "%j")
  remaining=0

  for task in "${TASKS[@]}"; do
    stage=${task%%:*}; qid=${task#*:}
    name="mf-${stage:0:1}-$qid"
    [[ -f "$STATE_DIR/$stage-$qid.done" || -f "$STATE_DIR/$stage-$qid.failed" ]] && continue

    if task_done "$stage" "$qid"; then
      touch "$STATE_DIR/$stage-$qid.done"
      echo "$(date) done $task"
      continue
    fi

    remaining=$((remaining + 1))
    grep -qx "$name" <<<"$QUEUE" && continue

    tries=$(cat "$STATE_DIR/$stage-$qid.tries" 2>/dev/null || echo 0)
    max=$MAX_TRIES_LANGMEM; time=$LANGMEM_TIME
    [[ "$stage" == graphiti ]] && { max=$MAX_TRIES_GRAPHITI; time=$GRAPHITI_TIME; }

    if (( tries >= max )); then
      touch "$STATE_DIR/$stage-$qid.failed"
      echo "$(date) FAILED $task after $tries submissions"
      continue
    fi

    # 每个框架同一时间只有一个作业在队列里；ONE_STAGE=1 时全部只有一个
    grep -q "^mf-${stage:0:1}-" <<<"$QUEUE" && continue
    [[ "${ONE_STAGE:-0}" == 1 ]] && grep -q "^mf-" <<<"$QUEUE" && continue

    job=$(sbatch --parsable --time="$time" --job-name="$name" \
      --export=ALL,STAGE="$stage",QID="$qid",INPUT="$INPUT",RUN_NAME="$RUN_NAME",CHAIN_LEFT=0 \
      hpc/run_smoke.sbatch) || { echo "$(date) sbatch failed for $task"; continue; }
    echo $((tries + 1)) > "$STATE_DIR/$stage-$qid.tries"
    echo "$job $task try=$((tries + 1))" >> "$STATE_DIR/jobs.txt"
    echo "$(date) submitted $job $task try=$((tries + 1))"
    QUEUE+=$'\n'"$name"
  done

  if (( remaining == 0 )); then
    echo "$(date) all tasks finished: $(ls "$STATE_DIR"/*.done 2>/dev/null | wc -l) done, $(ls "$STATE_DIR"/*.failed 2>/dev/null | wc -l) failed"
    break
  fi
  sleep 120
done
