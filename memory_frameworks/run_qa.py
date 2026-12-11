import argparse
import asyncio
import json
import os
import re
from pathlib import Path

from openai import AsyncOpenAI

from llm_backend import LLM_BACKEND, THINKING_BUDGET, WRITE_THINKING, make_http_client, write_params


LLM_MODEL = os.getenv("LLM_MODEL", "Qwen/Qwen3.8-27B")
LLM_API_BASE = os.getenv("LLM_API_BASE", "http://127.0.0.1:8000/v1")

# 评测用的 judge 可以和生成模型分开部署，默认与生成模型相同
JUDGE_MODEL = os.getenv("JUDGE_MODEL", LLM_MODEL)
JUDGE_API_BASE = os.getenv("JUDGE_API_BASE", LLM_API_BASE)

API_KEY = os.getenv("OPENAI_API_KEY", "EMPTY")
# 判分模型的思考强度；gpt-oss 无法关闭思考，空字符串表示不传
JUDGE_REASONING_EFFORT = os.getenv("JUDGE_REASONING_EFFORT", "low")


# 生成与判分 prompt 改编自 LongMemEval (src/evaluation/evaluate_qa.py)
ANSWER_PROMPT = """I will give you several memories retrieved from past conversations between you and a user. Please answer the question based on the relevant memories. If the memories do not contain the information needed, say that you don't know.

Memories:

{context}

Current Date: {question_date}
Question: {question}
Answer:"""

JUDGE_DEFAULT = """I will give you a question, a correct answer, and a response from a model. Please answer yes if the response contains the correct answer. Otherwise, answer no. If the response is equivalent to the correct answer or contains all the intermediate steps to get the correct answer, you should also answer yes. If the response only contains a subset of the information required by the answer, answer no.

Question: {question}

Correct Answer: {answer}

Model Response: {response}

Is the model response correct? Answer yes or no only."""

JUDGE_TEMPORAL = """I will give you a question, a correct answer, and a response from a model. Please answer yes if the response contains the correct answer. Otherwise, answer no. If the response is equivalent to the correct answer or contains all the intermediate steps to get the correct answer, you should also answer yes. If the response only contains a subset of the information required by the answer, answer no. In addition, do not penalize off-by-one errors for the number of days. If the question asks for the number of days/weeks/months, etc., and the model makes off-by-one errors (e.g., predicting 19 days when the answer is 18), the model's response is still correct.

Question: {question}

Correct Answer: {answer}

Model Response: {response}

Is the model response correct? Answer yes or no only."""

JUDGE_KNOWLEDGE_UPDATE = """I will give you a question, a correct answer, and a response from a model. Please answer yes if the response contains the correct answer. Otherwise, answer no. If the response contains some previous information along with an updated answer, the response should be considered as correct as long as the updated answer is the required answer.

Question: {question}

Correct Answer: {answer}

Model Response: {response}

Is the model response correct? Answer yes or no only."""

JUDGE_ABSTENTION = """I will give you an unanswerable question, an explanation, and a response from a model. Please answer yes if the model correctly identifies the question as unanswerable. The model could say that the information is incomplete, or some other information is given but the asked information is not.

Question: {question}

Explanation: {answer}

Model Response: {response}

Does the model correctly identify the question as unanswerable? Answer yes or no only."""


def judge_prompt(item, response):
    if item["question_id"].endswith("_abs"):
        template = JUDGE_ABSTENTION
    elif item["question_type"] == "temporal-reasoning":
        template = JUDGE_TEMPORAL
    elif item["question_type"] == "knowledge-update":
        template = JUDGE_KNOWLEDGE_UPDATE
    else:
        template = JUDGE_DEFAULT

    return template.format(
        question=item["question"],
        answer=item["answer"],
        response=response,
    )


def truncate(text, max_chars):
    if max_chars is None or len(text) <= max_chars:
        return text

    return text[:max_chars]


def strip_thinking(text):
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()


async def chat(client, model, prompt, max_tokens, extra_body):
    response = await client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        max_tokens=max_tokens,
        extra_body=extra_body or None,
    )

    choice = response.choices[0]
    text = strip_thinking(choice.message.content)

    if not text:
        raise RuntimeError(f"{model} returned no answer text (finish_reason={choice.finish_reason})")

    return text


async def run_item(gen_client, judge_client, result, args):
    # 上下文由框架的官方格式在检索时生成（Graphiti: search_results_to_context_string；LangMem: 搜索工具的输出格式）
    context = truncate(result["context"], args.max_context_chars)

    hypothesis = await chat(
        gen_client,
        LLM_MODEL,
        ANSWER_PROMPT.format(
            context=context,
            question_date=result["question_date"],
            question=result["question"],
        ),
        args.max_answer_tokens or None,
        None,
    )

    record = {
        "question_id": result["question_id"],
        "question_type": result["question_type"],
        "is_abs": result["question_id"].endswith("_abs"),
        "framework": args.framework,
        "max_context_chars": args.max_context_chars,
        "llm_model": LLM_MODEL,
        "llm_backend": LLM_BACKEND,
        "write_thinking": WRITE_THINKING,
        "thinking_budget": THINKING_BUDGET,
        "question": result["question"],
        "answer": result["answer"],
        "context_chars": len(context),
        "context": context,
        "hypothesis": hypothesis,
        # 粗略提示，仅用于人工复核时排序，不作为正确率
        "answer_in_hypothesis": str(result["answer"]).lower() in hypothesis.lower(),
        "correct": None,
    }

    if judge_client is not None:
        await judge_record(judge_client, record, args)

    return record


async def judge_record(judge_client, record, args):
    verdict = await chat(
        judge_client,
        JUDGE_MODEL,
        judge_prompt(record, record["hypothesis"]),
        args.max_judge_tokens,
        {"reasoning_effort": JUDGE_REASONING_EFFORT} if JUDGE_REASONING_EFFORT else None,
    )

    record.pop("judge_error", None)
    record["judge_model"] = JUDGE_MODEL
    record["judge_reasoning_effort"] = JUDGE_REASONING_EFFORT or None
    record["judge_raw"] = verdict
    record["correct"] = verdict.lower().startswith("yes")


async def judge_existing(output, args):
    with output.open(encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]

    judge_client = AsyncOpenAI(base_url=JUDGE_API_BASE, api_key=API_KEY)
    semaphore = asyncio.Semaphore(args.concurrency)

    async def worker(i, record):
        if "error" in record or record.get("correct") is not None:
            return

        async with semaphore:
            try:
                await judge_record(judge_client, record, args)
            except Exception as e:
                record["judge_error"] = repr(e)

        print(f"[{i}/{len(records)}] {record['question_id']} correct={record.get('correct')} judge_error={record.get('judge_error')}")

    await asyncio.gather(*(worker(i, r) for i, r in enumerate(records, 1)))

    tmp = output.with_suffix(".tmp")

    with tmp.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    tmp.replace(output)


def summarize(output):
    with output.open(encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]

    ok = [r for r in records if "error" not in r]
    print(f"\n{output}: {len(ok)} answered, {len(records) - len(ok)} errors")

    scored = [r for r in ok if r.get("correct") is not None]

    if scored:
        acc = sum(r["correct"] for r in scored) / len(scored)
        print(f"judge accuracy {acc:.3f} ({len(scored)} judged, {len(ok) - len(scored)} not judged)")


def load_results(path):
    with open(path, encoding="utf-8") as f:
        return [
            r for r in (json.loads(line) for line in f if line.strip())
            if "error" not in r
        ]


def load_done(output):
    if not output.exists():
        return set()

    with output.open(encoding="utf-8") as f:
        return {
            r["question_id"]
            for r in (json.loads(line) for line in f if line.strip())
            if "error" not in r
        }


async def main(args):
    output = Path(args.output or f"results/qa/{args.framework}.jsonl")

    if args.judge_only:
        if not output.exists():
            raise SystemExit(f"--judge-only needs an existing answer file: {output}")

        await judge_existing(output, args)
        summarize(output)
        return

    results = load_results(args.input or f"results/{args.framework}/results.jsonl")

    if args.limit is not None:
        results = results[:args.limit]

    output.parent.mkdir(parents=True, exist_ok=True)

    done = load_done(output) if args.resume else set()

    if not args.resume and output.exists():
        output.unlink()

    # 答题与写入用同一套思考设置（write_params）；限制思考时 max_tokens 另加思考上限
    gen_client = AsyncOpenAI(base_url=LLM_API_BASE, api_key=API_KEY, http_client=make_http_client(write_params()))
    judge_client = AsyncOpenAI(base_url=JUDGE_API_BASE, api_key=API_KEY) if args.judge else None

    semaphore = asyncio.Semaphore(args.concurrency)
    lock = asyncio.Lock()

    async def worker(i, result):
        qid = result["question_id"]

        if qid in done:
            print(f"[{i}/{len(results)}] skip {qid}")
            return

        async with semaphore:
            try:
                record = await run_item(gen_client, judge_client, result, args)
            except Exception as e:
                record = {
                    "question_id": qid,
                    "framework": args.framework,
                    "error": repr(e),
                }

        async with lock:
            with output.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

        print(f"[{i}/{len(results)}] {qid} hint={record.get('answer_in_hypothesis')} correct={record.get('correct')}")

    await asyncio.gather(*(worker(i, r) for i, r in enumerate(results, 1)))

    summarize(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--framework", choices=["langmem", "graphiti"], required=True)
    parser.add_argument("--input")
    parser.add_argument("--output")
    parser.add_argument("--max-context-chars", type=int, help="按字符截断上下文，用于等预算对比")
    parser.add_argument("--max-answer-tokens", type=int, default=512,
                        help="0 表示不传 max_tokens，用服务端默认（在线服务思考内容可能计入 max_tokens）")
    parser.add_argument("--max-judge-tokens", type=int, default=2048,
                        help="判分的输出预算，需容纳判分模型的思考内容")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--judge", action="store_true", help="启用 LLM judge；默认只生成答案，留给人工标注")
    parser.add_argument("--judge-only", action="store_true",
                        help="不生成答案，只给 --output 里已有答案、尚未判分的记录补判分")

    args = parser.parse_args()

    asyncio.run(main(args))
