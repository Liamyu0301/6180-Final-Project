#!/usr/bin/env bash
# local/run_graphiti_deepseek.sh — 本机用 DeepSeek 接口跑一道题的 Graphiti 写入、检索和答题
# 用法: 先 export 下面"必填"的变量，再 bash local/run_graphiti_deepseek.sh <question_id> [input.json]
# 对应文件: run_graphiti.py、run_qa.py、llm_backend.py（LLM_BACKEND=deepseek）
set -euo pipefail

QID="${1:?usage: run_graphiti_deepseek.sh <question_id> [input.json]}"
INPUT="${2:-samples/sample.json}"
cd "$(dirname "$0")/.."

# Neo4j 账号从 .env 读取（不打印）
[[ -f .env ]] && { set -a; source .env; set +a; }

# 必填：DeepSeek 接口地址与 key、向量服务地址、Neo4j
: "${LLM_API_BASE:?export LLM_API_BASE=<DeepSeek OpenAI 兼容地址>}"
: "${OPENAI_API_KEY:?export OPENAI_API_KEY=<DeepSeek key>}"
: "${EMBED_API_BASE:?export EMBED_API_BASE=<向量服务地址>}"
: "${NEO4J_URI:?NEO4J_URI missing (.env)}"
# 每道题开始时 Graphiti 会清空这个 Neo4j 里的全部数据
[[ "${NEO4J_WIPE_OK:-}" == 1 ]] || { echo "NEO4J_URI 指向的库会被清空；确认后 export NEO4J_WIPE_OK=1"; exit 1; }

export LLM_BACKEND=deepseek
export LLM_MODEL="${LLM_MODEL:-deepseek-flash}"
export EMBED_MODEL="${EMBED_MODEL:-Qwen/Qwen3-Embedding-0.6B}"
export EMBED_DIM="${EMBED_DIM:-1024}"
export WRITE_THINKING=default THINKING_BUDGET=0

PY="${PY:-.venv/Scripts/python}"
RUN_NAME="${RUN_NAME:-deepseek-flash}"
OUT="results/$RUN_NAME/graphiti-$QID"

"$PY" run_graphiti.py --input "$INPUT" --question-ids "$QID" --path-limit 50 --resume \
  --output "$OUT/graphiti/results.jsonl"

# 思考内容可能计入 max_tokens，答题不设上限（0 = 用服务端默认）
"$PY" run_qa.py --framework graphiti --resume --max-answer-tokens 0 \
  --input "$OUT/graphiti/results.jsonl" --output "$OUT/qa/graphiti.jsonl"
