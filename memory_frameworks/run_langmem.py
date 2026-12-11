import argparse
import asyncio
import json
import os
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langgraph.store.memory import InMemoryStore
from langmem import create_memory_store_manager
from langmem.utils import dumps

from llm_backend import (
    LLM_BACKEND,
    LLM_TIMEOUT,
    THINKING_BUDGET,
    WRITE_THINKING,
    append_jsonl,
    diff_records,
    make_http_client,
    request_counts,
    trace_context,
    run_log,
    setup_run_log,
    take_log_records,
    trace_to,
    write_params,
)


LLM_MODEL = os.getenv("LLM_MODEL", "qwen3.8-27b")
LLM_API_BASE = os.getenv("LLM_API_BASE", "http://127.0.0.1:8000/v1")

EMBED_MODEL = os.getenv("EMBED_MODEL", "Qwen/Qwen3-Embedding-0.6B")
EMBED_API_BASE = os.getenv("EMBED_API_BASE", "http://127.0.0.1:8001/v1")
EMBED_DIM = int(os.getenv("EMBED_DIM", "1024"))

API_KEY = os.getenv("OPENAI_API_KEY", "EMPTY")
# LangMem 的 prompt 要求删除错误/冗余记忆，但入口函数默认不给删除工具；不给时模型会用 PatchDoc 删整条文档而被 trustcall 丢弃
ENABLE_DELETES = os.getenv("LANGMEM_ENABLE_DELETES", "1") == "1"


def parse_date(value):
    formats = [
        "%Y/%m/%d (%a) %H:%M",
        "%Y/%m/%d",
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d",
    ]

    for fmt in formats:
        try:
            return datetime.strptime(value, fmt).replace(tzinfo=timezone.utc)
        except ValueError:
            pass

    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def session_to_messages(session_date, session):
    messages = []

    for i, turn in enumerate(session):
        content = turn["content"]

        if i == 0:
            content = f"[Conversation date: {session_date}]\n{content}"

        messages.append({
            "role": turn["role"],
            "content": content,
        })

    return messages


def create_llm():
    return ChatOpenAI(
        model=LLM_MODEL,
        base_url=LLM_API_BASE,
        api_key=API_KEY,
        use_responses_api=False,
        timeout=LLM_TIMEOUT,
        http_async_client=make_http_client(write_params()),
    )


def create_embeddings():
    return OpenAIEmbeddings(
        model=EMBED_MODEL,
        base_url=EMBED_API_BASE,
        api_key=API_KEY,
        check_embedding_ctx_length=False,
        timeout=LLM_TIMEOUT,
        http_async_client=make_http_client(),
    )


def serialize_value(value):
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")

    return value


async def snapshot_store(manager):
    memories = await manager.asearch(query=None, limit=100000)

    return {
        memory.key: {"key": memory.key, "value": serialize_value(memory.value)}
        for memory in memories
    }


def serialize_search_item(item, rank=None, sources=None):
    result = {
        "namespace": list(item.namespace),
        "key": item.key,
        "value": serialize_value(item.value),
        "score": item.score,
        "created_at": item.created_at.isoformat() if item.created_at else None,
        "updated_at": item.updated_at.isoformat() if item.updated_at else None,
    }

    if rank is not None:
        result["rank"] = rank

    if sources is not None:
        result["source_session_ids"] = sources.get(item.key, [])

    return result


def memories_context(memories):
    # 与官方 create_search_memory_tool 的输出相同（utils.dumps([m.dict() ...])），去掉 created_at/updated_at：
    # 它们是本次测试写入时的墙钟时间，不是对话时间；外层 <memories> 标签同 create_memory_store_manager 文档示例
    items = [
        {k: v for k, v in memory.dict().items() if k not in ("created_at", "updated_at")}
        for memory in memories
    ]

    return f"<memories>\n{dumps(items)}\n</memories>"


async def run_item(item, output):
    store = InMemoryStore(
        index={
            "dims": EMBED_DIM,
            "embed": create_embeddings(),
        }
    )

    manager = create_memory_store_manager(
        create_llm(),
        namespace=("memories",),
        store=store,
        enable_deletes=ENABLE_DELETES,
    )

    sessions = sorted(
        zip(
            item["haystack_session_ids"],
            item["haystack_dates"],
            item["haystack_sessions"],
        ),
        key=lambda x: parse_date(x[1]),
    )

    qid = item["question_id"]
    llm_trace_path = trace_file(output, qid, "llm")
    growth_path = trace_file(output, qid, "growth")
    trace_to(llm_trace_path)
    take_log_records()
    growth_path.write_text("", encoding="utf-8")

    ingestion_log = []
    sources = {}
    ingest_start = time.time()

    for step, (session_id, session_date, session) in enumerate(sessions, 1):
        before = await snapshot_store(manager)
        counts_before = request_counts()
        start = time.time()

        with trace_context(phase="ingest", session_id=session_id):
            changes = await manager.ainvoke({
                "messages": session_to_messages(session_date, session)
            })

        elapsed = time.time() - start
        after = await snapshot_store(manager)
        counts_after = request_counts()
        diff = diff_records(before, after)

        for record in diff["added"]:
            sources.setdefault(record["key"], []).append(session_id)

        for record in diff["changed"]:
            sources.setdefault(record["id"], []).append(session_id)

        append_jsonl(growth_path, {
            "step": step,
            "session_id": session_id,
            "session_date": session_date,
            "n_messages": len(session),
            "session_chars": sum(len(turn["content"]) for turn in session),
            "elapsed_s": round(elapsed, 2),
            "requests": {k: counts_after[k] - counts_before[k] for k in counts_after},
            "returned": changes,
            "store_size": len(after),
            "memories": diff,
            "framework_log": take_log_records(),
        })

        ingestion_log.append({
            "session_id": session_id,
            "session_date": session_date,
            "memory_changes": changes,
        })

    ingest_seconds = time.time() - ingest_start
    ingest_requests = request_counts()
    retrieval_start = time.time()

    with trace_context(phase="retrieval"):
        retrieved = await manager.asearch(query=item["question"])

    retrieval_seconds = time.time() - retrieval_start

    all_memories = await manager.asearch(
        query=None,
        limit=100000,
    )

    return {
        "question_id": item["question_id"],
        "question_type": item["question_type"],
        "question": item["question"],
        "answer": item["answer"],
        "question_date": item["question_date"],
        "answer_session_ids": item["answer_session_ids"],
        "framework": "langmem",
        "llm_model": LLM_MODEL,
        "embedding_model": EMBED_MODEL,
        "run_config": {
            "llm_backend": LLM_BACKEND,
            "write_thinking": WRITE_THINKING,
            "thinking_budget": THINKING_BUDGET,
            "llm_temperature": "server default (not sent)",
            "query_limit": "manager default",
            "search_limit": "asearch default",
            "enable_deletes": ENABLE_DELETES,
            "langmem_version": version("langmem"),
            "n_sessions": len(sessions),
        },
        "timing": {
            "ingest_seconds": round(ingest_seconds, 1),
            "retrieval_seconds": round(retrieval_seconds, 1),
        },
        "requests": {
            "ingest": ingest_requests,
            "retrieval": {k: v - ingest_requests[k] for k, v in request_counts().items()},
        },
        "trace_files": {"llm": str(llm_trace_path), "growth": str(growth_path)},
        "retrieved": [
            serialize_search_item(memory, rank=i, sources=sources)
            for i, memory in enumerate(retrieved, 1)
        ],
        "context": memories_context(retrieved),
        "all_memories": [
            serialize_search_item(memory, sources=sources)
            for memory in all_memories
        ],
        "ingestion_log": ingestion_log,
    }


def item_path(output, qid):
    return output.parent / "items" / f"{qid}.json"


def trace_file(output, qid, kind):
    return output.parent / "items" / f"{qid}.{kind}.jsonl"


def item_completed(output, qid):
    path = item_path(output, qid)

    if not path.exists():
        return False

    try:
        with path.open(encoding="utf-8") as f:
            result = json.load(f)
        return "error" not in result
    except Exception:
        return False


def save_item(output, result):
    path = item_path(output, result["question_id"])
    path.parent.mkdir(parents=True, exist_ok=True)

    tmp = path.with_suffix(".tmp")

    with tmp.open("w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    tmp.replace(path)


def build_jsonl(output, samples):
    output.parent.mkdir(parents=True, exist_ok=True)

    with output.open("w", encoding="utf-8") as fout:
        for item in samples:
            path = item_path(output, item["question_id"])

            if not path.exists():
                continue

            with path.open(encoding="utf-8") as f:
                result = json.load(f)

            fout.write(json.dumps(result, ensure_ascii=False) + "\n")


async def main(args):
    with open(args.input, encoding="utf-8") as f:
        samples = json.load(f)

    if args.limit is not None:
        samples = samples[:args.limit]

    if args.question_ids:
        wanted = args.question_ids.split(",")
        samples = [item for item in samples if item["question_id"] in wanted]

    output = Path(args.output)
    setup_run_log(output.parent / "run.log")

    try:
        for i, item in enumerate(samples, 1):
            qid = item["question_id"]

            if args.resume and item_completed(output, qid):
                print(f"[{i}/{len(samples)}] skip {qid}")
                continue

            print(f"[{i}/{len(samples)}] {qid}")
            run_log.info("=== item %s (%d/%d)", qid, i, len(samples))

            try:
                result = await run_item(item, output)
            except Exception as e:
                run_log.exception("item %s failed", qid)
                result = {
                    "question_id": qid,
                    "question_type": item.get("question_type"),
                    "question": item.get("question"),
                    "framework": "langmem",
                    "error": repr(e),
                }

            save_item(output, result)

    finally:
        build_jsonl(output, samples)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--input", default="samples/sample.json")
    parser.add_argument("--output", default="results/langmem/results.jsonl")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--question-ids", help="只跑这些题，逗号分隔")

    asyncio.run(main(parser.parse_args()))