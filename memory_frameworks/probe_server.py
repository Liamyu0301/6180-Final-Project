"""探测 Ollama 服务端是否满足 run_graphiti / run_langmem / run_qa 的接口要求。

用法：先设好 LLM_API_BASE（如 http://<地址>:<端口>/v1）、LLM_MODEL、EMBED_API_BASE、EMBED_MODEL，
可选 JUDGE_MODEL / JUDGE_API_BASE（与 run_qa 同名），再运行 python probe_server.py。只发送下面写死的合成句子，不读取任何数据集。
"""

import json
import os
import time
import urllib.request

LLM_API_BASE = os.environ["LLM_API_BASE"].rstrip("/")
LLM_MODEL = os.environ["LLM_MODEL"]
EMBED_API_BASE = os.getenv("EMBED_API_BASE", LLM_API_BASE).rstrip("/")
EMBED_MODEL = os.environ["EMBED_MODEL"]
API_KEY = os.getenv("OPENAI_API_KEY", "EMPTY")
NATIVE_ROOT = LLM_API_BASE[:-3] if LLM_API_BASE.endswith("/v1") else LLM_API_BASE


def post(url, body, timeout=600):
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {API_KEY}"},
    )
    start = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8")), time.time() - start
    except urllib.error.HTTPError as e:
        return {"http_error": e.code, "body": e.read().decode("utf-8", "replace")[:500]}, time.time() - start


def get(url):
    try:
        with urllib.request.urlopen(url, timeout=30) as r:
            return json.loads(r.read().decode("utf-8"))
    except Exception as e:
        return {"error": repr(e)}


def describe_message(resp):
    if "choices" not in resp:
        return resp
    choice = resp["choices"][0]
    msg = choice["message"]
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning") or msg.get("reasoning_content") or ""
    return {
        "finish_reason": choice.get("finish_reason"),
        "content": content[:300],
        "content_has_think_tag": "<think>" in content or "</think>" in content,
        "reasoning_field_chars": len(reasoning),
        "tool_calls": [
            (c["function"]["name"], c["function"]["arguments"]) for c in (msg.get("tool_calls") or [])
        ],
        "usage": resp.get("usage"),
    }


def chat(messages, **extra):
    body = {"model": LLM_MODEL, "messages": messages, "temperature": 0, **extra}
    resp, secs = post(f"{LLM_API_BASE}/chat/completions", body)
    return describe_message(resp), round(secs, 1)


def show(title, value):
    print(f"\n=== {title}")
    print(json.dumps(value, ensure_ascii=False, indent=2))


show("P1 模型列表 /v1/models", get(f"{LLM_API_BASE}/models"))

schema = {
    "type": "object",
    "properties": {"name": {"type": "string"}, "count": {"type": "integer"}},
    "required": ["name", "count"],
}
result = chat(
    [{"role": "user", "content": "Alice has 3 cats. Extract the person's name and the number of cats."}],
    max_tokens=4096,
    response_format={"type": "json_schema", "json_schema": {"name": "Pets", "schema": schema}},
)
try:
    result[0]["content_parses_as_json"] = json.loads(result[0]["content"]) if isinstance(result[0], dict) else None
except Exception as e:
    result[0]["content_parses_as_json"] = f"FAILED: {e!r}"
show("P2 json_schema 结构化输出（Graphiti 用）", result)

tools = [{
    "type": "function",
    "function": {
        "name": "save_fact",
        "description": "Save one fact about the user.",
        "parameters": {"type": "object", "properties": {"fact": {"type": "string"}}, "required": ["fact"]},
    },
}]
show("P3 强制工具调用 + 多个调用（LangMem 用）", chat(
    [{"role": "user", "content": "I moved to Boston in May and I adopted a dog named Max. Save each fact separately."}],
    max_tokens=4096,
    tools=tools,
    tool_choice="required",
))

judge = [{"role": "user", "content": "Question: What is 2+2?\nCorrect Answer: 4\nModel Response: The answer is 4.\n\nIs the model response correct? Answer yes or no only."}]
show("P4a 判分式短回答，不加参数，max_tokens=10", chat(judge, max_tokens=10))
show("P4b 同上 + reasoning_effort=none", chat(judge, max_tokens=10, reasoning_effort="none"))
show("P4c 同上 + chat_template_kwargs.enable_thinking=false", chat(judge, max_tokens=10, chat_template_kwargs={"enable_thinking": False}))

JUDGE_MODEL = os.getenv("JUDGE_MODEL")
JUDGE_API_BASE = os.getenv("JUDGE_API_BASE", LLM_API_BASE).rstrip("/")


def judge_chat(**extra):
    body = {"model": JUDGE_MODEL, "messages": judge, "temperature": 0, **extra}
    resp, secs = post(f"{JUDGE_API_BASE}/chat/completions", body)
    return describe_message(resp), round(secs, 1)


if JUDGE_MODEL:
    show(f"J1 判分模型 {JUDGE_MODEL}，按 run_qa 现状 max_tokens=10", judge_chat(max_tokens=10))
    show(f"J2 判分模型 {JUDGE_MODEL}，max_tokens=2048 + reasoning_effort=low", judge_chat(max_tokens=2048, reasoning_effort="low"))

ps = get(f"{NATIVE_ROOT}/api/ps")
show("P5 已加载模型的上下文长度 /api/ps", [
    {k: m.get(k) for k in ("name", "context_length", "size_vram")} for m in ps.get("models", [])
] if "models" in ps else ps)

emb, secs = post(f"{EMBED_API_BASE}/embeddings", {"model": EMBED_MODEL, "input": ["hello world"]})
show("P6 嵌入 /v1/embeddings", {
    "dim": len(emb["data"][0]["embedding"]) if "data" in emb else None,
    "secs": round(secs, 1),
    **({} if "data" in emb else {"error": emb}),
})
