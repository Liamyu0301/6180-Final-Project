"""LLM 后端参数适配（vLLM / Ollama / DeepSeek）与逐次请求记录。

run_graphiti / run_langmem 用 make_http_client() 构建 httpx 客户端交给 OpenAI SDK / LangChain，
用 trace_to() 指定当前题的请求记录文件，用 trace_context() 给之后发出的请求打阶段标签；
run_qa 用 thinking_off_params() 取当前后端关闭思考的请求参数。
"""

import base64
import contextlib
import contextvars
import json
import logging
import os
import time
import urllib.request
from pathlib import Path

import httpx


LLM_BACKEND = os.getenv("LLM_BACKEND", "vllm")
# 写入阶段（Graphiti / LangMem）是否关闭思考：default = 不传参数，用模型默认；off = 按后端关闭
WRITE_THINKING = os.getenv("WRITE_THINKING", "default")
# 写入阶段思考 token 上限（仅 vLLM 的 thinking_token_budget）；0 = 不限制
THINKING_BUDGET = int(os.getenv("THINKING_BUDGET", "0"))
LLM_TIMEOUT = float(os.getenv("LLM_TIMEOUT", "1800"))

if LLM_BACKEND not in ("vllm", "ollama", "deepseek"):
    raise ValueError(f"LLM_BACKEND must be vllm, ollama or deepseek, got {LLM_BACKEND!r}")

if WRITE_THINKING not in ("default", "off"):
    raise ValueError(f"WRITE_THINKING must be default or off, got {WRITE_THINKING!r}")

if THINKING_BUDGET and (LLM_BACKEND != "vllm" or WRITE_THINKING == "off"):
    raise ValueError("THINKING_BUDGET needs LLM_BACKEND=vllm and WRITE_THINKING=default")


def thinking_off_params():
    if LLM_BACKEND == "ollama":
        return {"reasoning_effort": "none"}

    if LLM_BACKEND == "deepseek":
        return {"thinking": {"type": "disabled"}}

    return {"chat_template_kwargs": {"enable_thinking": False}}


def write_params():
    if WRITE_THINKING == "off":
        return thinking_off_params()

    if THINKING_BUDGET:
        return {"thinking_token_budget": THINKING_BUDGET}

    return {}


# DeepSeek 思考模式没有思考上限参数，思考 token 计入 max_tokens；思考额度取其思考模式默认输出上限 64K
DEEPSEEK_THINKING_ALLOWANCE = 65536


def thinking_allowance(body):
    if body.get("thinking_token_budget"):
        return body["thinking_token_budget"]

    if LLM_BACKEND == "deepseek" and body.get("thinking", {}).get("type") != "disabled":
        return DEEPSEEK_THINKING_ALLOWANCE

    return 0


_context =contextvars.ContextVar("trace_context", default={})
_state = {"path": None, "chat": 0, "embeddings": 0}


@contextlib.contextmanager
def trace_context(**fields):
    token = _context.set({**_context.get(), **fields})

    try:
        yield
    finally:
        _context.reset(token)


def trace_to(path, append=False):
    # append=True 用于接着上一个作业续跑同一题：保留已有记录，序号接着往下编
    _state.update(path=Path(path) if path else None, chat=0, embeddings=0)
    _state["seq_offset"] = 0

    if _state["path"] is not None:
        _state["path"].parent.mkdir(parents=True, exist_ok=True)

        if append and _state["path"].exists():
            with _state["path"].open(encoding="utf-8") as f:
                _state["seq_offset"] = sum(1 for line in f if line.strip())
        else:
            _state["path"].write_text("", encoding="utf-8")


def request_counts():
    return {"chat": _state["chat"], "embeddings": _state["embeddings"]}


def _decode(raw):
    try:
        return json.loads(raw)
    except ValueError:
        return raw.decode("utf-8", "replace")


def _embedding_dim(embedding):
    # OpenAI SDK 默认请求 base64 编码的 float32 向量
    if isinstance(embedding, str):
        return len(base64.b64decode(embedding)) // 4

    return len(embedding)


def _record(endpoint, body, status, raw, elapsed, framework_max_tokens=None):
    if _state["path"] is None:
        return

    kind = "embeddings" if endpoint.endswith("/embeddings") else "chat"
    _state[kind] += 1
    response = _decode(raw)

    if kind == "embeddings":
        data = response.get("data", []) if isinstance(response, dict) else []
        request = {"model": body.get("model"), "input": body.get("input")}
        response = {"n": len(data), "dim": _embedding_dim(data[0]["embedding"])} if data else response
    else:
        request = body

    record = {
        "seq": _state.get("seq_offset", 0) + _state["chat"] + _state["embeddings"],
        "time": round(time.time(), 3),
        "context": _context.get(),
        "endpoint": endpoint,
        "status": status,
        "elapsed_s": round(elapsed, 2),
        "request": request,
        "response": response,
    }

    if framework_max_tokens is not None:
        record["max_tokens_from_framework"] = framework_max_tokens

    with _state["path"].open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


class TracingTransport(httpx.AsyncBaseTransport):
    def __init__(self, inject=None):
        self.inner = httpx.AsyncHTTPTransport()
        self.proxied = {}
        self.inject = inject or {}

    def _transport_for(self, url):
        # 传入自定义 transport 后 httpx 不再读代理环境变量；按 https_proxy / no_proxy 选择（HPC 计算节点只能经代理出网）
        proxy = urllib.request.getproxies_environment().get(url.scheme)

        if not proxy or urllib.request.proxy_bypass_environment(url.host):
            return self.inner

        if proxy not in self.proxied:
            self.proxied[proxy] = httpx.AsyncHTTPTransport(proxy=proxy)

        return self.proxied[proxy]

    async def handle_async_request(self, request):
        endpoint = request.url.path
        body = None
        framework_max_tokens = None

        if request.method == "POST" and request.content:
            body = json.loads(request.content)

            if endpoint.endswith("/chat/completions") and (self.inject or LLM_BACKEND == "deepseek"):
                body = {**self.inject, **body}

                # 框架给的 max_tokens 按不思考设计；思考计入 max_tokens 时再加上思考额度，答案仍有框架设计的全部预算
                if thinking_allowance(body) and body.get("max_tokens"):
                    framework_max_tokens = body["max_tokens"]
                    body["max_tokens"] = framework_max_tokens + thinking_allowance(body)

                headers = [(k, v) for k, v in request.headers.raw if k.lower() != b"content-length"]
                request = httpx.Request(
                    request.method,
                    request.url,
                    headers=headers,
                    content=json.dumps(body).encode("utf-8"),
                    extensions=request.extensions,
                )

        start = time.time()
        response = await self._transport_for(request.url).handle_async_request(request)
        raw = await httpx.Response(
            response.status_code,
            headers=response.headers,
            stream=response.stream,
            request=request,
        ).aread()
        elapsed = time.time() - start

        if body is not None:
            _record(endpoint, body, response.status_code, raw, elapsed, framework_max_tokens)

        headers = [
            (k, v) for k, v in response.headers.raw
            if k.lower() not in (b"content-encoding", b"content-length", b"transfer-encoding")
        ]

        return httpx.Response(response.status_code, headers=headers, content=raw, request=request)

    async def aclose(self):
        await self.inner.aclose()

        for transport in self.proxied.values():
            await transport.aclose()


run_log = logging.getLogger("run")


class _LogCollector(logging.Handler):
    def __init__(self):
        super().__init__(logging.WARNING)
        self.records = []

    def emit(self, record):
        self.records.append({
            "time": round(record.created, 3),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        })


_collector = _LogCollector()


def take_log_records():
    # 取走并清空上次调用以来框架记录的警告/错误，写进当前步的 growth 记录
    records = _collector.records
    _collector.records = []
    return records


def setup_run_log(path):
    # 框架自己的警告/错误（如 trustcall 丢弃补丁、Graphiti 重试）同时写到终端和 run.log
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(path, encoding="utf-8"), _collector],
        force=True,
    )
    run_log.setLevel(logging.INFO)


def append_jsonl(path, record):
    with Path(path).open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def diff_records(before, after):
    return {
        "added": [after[k] for k in after if k not in before],
        "removed": [before[k] for k in before if k not in after],
        "changed": [
            {
                "id": k,
                "fields": {
                    field: {"old": before[k].get(field), "new": value}
                    for field, value in after[k].items()
                    if before[k].get(field) != value
                },
            }
            for k in after
            if k in before and before[k] != after[k]
        ],
    }


def make_http_client(inject=None):
    return httpx.AsyncClient(
        transport=TracingTransport(inject),
        timeout=httpx.Timeout(LLM_TIMEOUT, connect=30),
    )
