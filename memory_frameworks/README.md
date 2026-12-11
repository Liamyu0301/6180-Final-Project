# Memory frameworks on LongMemEval: LangMem and Graphiti

Sub-project: how two open-source agent-memory frameworks grow a memory over a long chat history and recall
from it. Both are used the way their own documentation shows, with their source code unchanged. Every
write step is logged, so an answer can be traced back to the session it came from:
writes → memory store → retrieval rank → context → answer.

- **LangMem** 0.0.30 (`create_memory_store_manager`, the background memory manager), written and answered
  by Qwen3.8-27B on the university HPC cluster. 20 of 29 questions finished.
- **Graphiti** (graphiti-core 0.32.1, Neo4j 5.26). 2 questions finished on Qwen. Graphiti runs are moving
  to the DeepSeek API (`deepseek-flash`), with the embedding model and Neo4j still on the cluster.

Embeddings for both: Qwen3-Embedding-0.6B. Results so far: [`REPORT.md`](REPORT.md)
(Chinese original: [`REPORT_zh.md`](REPORT_zh.md)).

## Data

`samples/sample.json` holds 29 LongMemEval questions with their full histories (40–53 sessions each), cut
from `longmemeval_s_cleaned.json` (Wu et al., 2024, arXiv 2410.10813; MIT licence). `sample.py` rebuilds it
from the source file and `samples/sample_ids.json`. The 29 questions are single-session user facts (8),
multi-session aggregation (8), temporal reasoning (8) and knowledge update (5); 9 of them are
abstention questions. `samples/pipeline_check.json` is one question cut to three sessions, to check the
whole pipeline quickly.

## Results so far

Judged by hand by the author, with the LongMemEval judge rules (an abstention is right if it says the question cannot be
answered; a knowledge-update answer is right if it gives the new value, even next to the old one). Per item:
`results/judgments.jsonl`.

| Question type | LangMem (Qwen) | Graphiti (Qwen, no communities) |
|---|---|---|
| Single-session user fact | 8 / 8 | 2 / 2 |
| Knowledge update | 5 / 5 (1 hedged) | – |
| Multi-session aggregation | 5 / 7 (1 hedged) | – |
| Temporal reasoning | not run yet (0 / 8) | – |

Both LangMem misses are counting questions across sessions. In both, every fact had been written to memory;
the one that was missed sat in a long memory about another topic and was not in the top 10 at retrieval.
The writer model also attached probability and reliability notes to 651 of the 776 final memories (e.g.
"user's time figures unreliable, p=0.7"), and one hedged answer repeats such a note. Details, the trace of
every miss, and the threats to validity are in `REPORT.md`.

## Files

| Path | What |
|---|---|
| `run_langmem.py` | LangMem: one `manager.ainvoke` per session, then `manager.asearch(query=question)` |
| `run_graphiti.py` | Graphiti: one message episode per session, `build_communities()` after ingestion, `search_()` with the default recipe |
| `run_qa.py` | Answers from the saved context; optional LLM judge (`--judge`, `--judge-only`) |
| `llm_backend.py` | Backend switch (vLLM / Ollama / DeepSeek), thinking settings, and a transport that logs every model request |
| `probe_server.py` | Checks a model server before a run (JSON-schema output, tool calls, thinking switch, context length) |
| `hpc/` | Slurm scripts: `dispatch.sbatch` (one job per question and framework), `run_smoke.sbatch` (Qwen + embedding + Neo4j on one GPU node), `run_graphiti_api.sbatch` (Graphiti with the DeepSeek API, questions in parallel) |
| `local/run_graphiti_deepseek.sh` | One Graphiti question on a local machine with the DeepSeek API |
| `analysis/` | `official_qwen_trace.py` (per-question trace), `official_qwen_store_stats.py` (memory-store statistics) |
| `results/official-sample.tar.gz` | Per question: final memory store / graph and retrieval (`items/<qid>.json`), every write step (`<qid>.growth.jsonl`), and the answer (`qa/`). The raw request logs (185 MB) are left out |
| `results/judgments.jsonl` | Question, gold answer, model answer and verdict for each finished question |

## Reproduce the analysis

From this folder:

```bash
tar xzf results/official-sample.tar.gz -C results
python analysis/official_qwen_trace.py results/official-sample samples/sample.json analysis/generated/out/official_qwen
python analysis/official_qwen_store_stats.py results/official-sample
```

## Run the benchmark

### Setup on the cluster

The Slurm scripts expect this layout under `W=/scratch/$USER/memory-bench`:

| Path | What |
|---|---|
| `$W/mint-memory-sys/` | the contents of this folder |
| `$W/envs/vllm/` | conda environment with vLLM |
| `$W/envs/bench/` | environment for the benchmark scripts, pinned in `hpc/requirements-bench.txt` |
| `$W/models/qwen3.8-27b/`, `$W/models/qwen3-embedding-0.6b/` | model weights |
| `$W/software/neo4j-5.26.sif` | Neo4j Apptainer image |

```bash
uv venv --python $W/envs/vllm/bin/python $W/envs/bench
uv pip install --python $W/envs/bench/bin/python -r $W/mint-memory-sys/hpc/requirements-bench.txt
```

### LangMem (Qwen on the cluster)

```bash
cd $W/mint-memory-sys && RUN_NAME=official-sample INPUT=samples/sample.json STAGES=langmem sbatch hpc/dispatch.sbatch
```

The dispatcher submits one GPU job per question and resubmits unfinished ones (`MAX_TRIES_LANGMEM`, default
2). It has a 2-day limit; submit the same command again to continue, finished questions are skipped.

### Graphiti (DeepSeek API, embedding model and Neo4j on the cluster)

The API key is read when the job runs, from `~/.deepseek_key` (mode 600). Do not pass it on the command line
or in the submit environment: Slurm stores both.

```bash
umask 077; read -rsp "DeepSeek key: " k; printf "%s" "$k" > ~/.deepseek_key; unset k
cd $W/mint-memory-sys && LLM_API_BASE=https://api.deepseek.com RUN_NAME=deepseek-flash-sample PARALLEL=29 sbatch hpc/run_graphiti_api.sbatch
shred -u ~/.deepseek_key   # after the runs
```

`QIDS="<id> <id>"` runs only some questions. A question that is not finished when the job ends continues
from its last step when the same command is submitted again.

## Where the harness departs from the frameworks' defaults

| Where | What | Why |
|---|---|---|
| `llm_backend.py` | With DeepSeek and thinking on, 65,536 tokens are added to the framework's `max_tokens` | DeepSeek counts thinking against `max_tokens`; Graphiti's 16,384 was used up by thinking and the reply came back empty |
| `run_graphiti.py` | `label_propagation` is replaced at run time by a copy with an iteration cap, taken from getzep/graphiti PR #1356 (closed, not merged) | In graphiti-core 0.32.1 it is an unbounded loop; on our graphs `build_communities()` never returned |
| `run_graphiti.py` | A reply that copies the JSON schema instead of filling it is re-requested up to 3 times | DeepSeek supports only `json_object` mode. `extract_timestamps` keeps copying the schema, so those edges are stored without timestamps (accepted) |
| `run_graphiti.py` | Graphiti's anonymous telemetry is turned off | as its README describes |
| `run_langmem.py` | Each session's first message is prefixed with `[Conversation date: …]` | the messages carry no timestamps, and the sessions of one question span weeks to months |
| `run_qa.py` | The answer prompt is LongMemEval's, with one added sentence ("If the memories do not contain the information needed, say that you don't know.") | under review |
