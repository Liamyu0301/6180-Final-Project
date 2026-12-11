import argparse
import re
import sys
from types import SimpleNamespace
import asyncio
import json
import os
import time
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from importlib.metadata import version
from pathlib import Path

# Graphiti 默认开启匿名遥测，创建实例时向 PostHog 发送环境与组件类型；按 README "How to Disable Telemetry" 关闭
os.environ["GRAPHITI_TELEMETRY_ENABLED"] = "false"

from openai import AsyncOpenAI
from pydantic import ValidationError
from graphiti_core import Graphiti
from graphiti_core.nodes import EpisodeType
from graphiti_core.llm_client.config import LLMConfig
from graphiti_core.llm_client.openai_generic_client import OpenAIGenericClient
from graphiti_core.embedder.openai import OpenAIEmbedder, OpenAIEmbedderConfig
from graphiti_core.cross_encoder.openai_reranker_client import OpenAIRerankerClient
from graphiti_core.search.search_config import DEFAULT_SEARCH_LIMIT
from graphiti_core.search.search_filters import SearchFilters
from graphiti_core.search.search_helpers import search_results_to_context_string
from graphiti_core.search.search_utils import (
    DEFAULT_MIN_SCORE,
    MAX_SEARCH_DEPTH,
    edge_fulltext_search,
    edge_similarity_search,
    edge_bfs_search,
    node_fulltext_search,
    node_similarity_search,
    node_bfs_search,
    episode_fulltext_search,
)
from graphiti_core.utils.maintenance.graph_data_operations import clear_data
from graphiti_core.utils.maintenance import community_operations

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
    thinking_off_params,
    trace_to,
    write_params,
)


LLM_MODEL = os.getenv("LLM_MODEL", "qwen3.8-27b")
LLM_API_BASE = os.getenv("LLM_API_BASE", "http://127.0.0.1:8000/v1")

EMBED_MODEL = os.getenv("EMBED_MODEL", "Qwen/Qwen3-Embedding-0.6B")
EMBED_API_BASE = os.getenv("EMBED_API_BASE", "http://127.0.0.1:8001/v1")
EMBED_DIM = int(os.getenv("EMBED_DIM", "1024"))

API_KEY = os.getenv("OPENAI_API_KEY", "EMPTY")
# 向量服务单独的 key，LLM 换成在线服务时不把它的 key 发给向量服务
EMBED_API_KEY = os.getenv("EMBED_API_KEY", "EMPTY")
# 不设时用 Graphiti 自己的默认并发
MAX_COROUTINES = int(os.environ["GRAPHITI_MAX_COROUTINES"]) if os.getenv("GRAPHITI_MAX_COROUTINES") else None
# OpenAIGenericClient 文档：DeepSeek 不支持 json_schema，用 json_object
STRUCTURED_OUTPUT_MODE = "json_object" if LLM_BACKEND == "deepseek" else "json_schema"

# --user-facts-only 时传给 add_episode 的 custom_extraction_instructions（旧版 graphiti-core 可能没有该参数）
USER_FACTS_ONLY = (
    "Only extract facts about the user: their experiences, possessions, people they know, "
    "events, dates, quantities and preferences. Do not extract the assistant's advice, "
    "suggestions or general knowledge."
)


# graphiti-core 0.32.1 的 label_propagation 是没有上限的 while True，两节点互换社区时永不收敛，build_communities 卡死；
# 照搬未合并的 getzep/graphiti PR #1356：迭代上限 len(projection) * 10 + 10，其余规则不变
def bounded_label_propagation(projection):
    community_map = {uuid: i for i, uuid in enumerate(projection.keys())}
    max_iterations = len(projection) * 10 + 10

    for _ in range(max_iterations):
        no_change = True
        new_community_map = {}

        for uuid, neighbors in projection.items():
            curr_community = community_map[uuid]

            community_candidates = defaultdict(int)
            for neighbor in neighbors:
                community_candidates[community_map[neighbor.node_uuid]] += neighbor.edge_count
            community_lst = [
                (count, community) for community, count in community_candidates.items()
            ]

            community_lst.sort(reverse=True)
            candidate_rank, community_candidate = community_lst[0] if community_lst else (0, -1)
            if community_candidate != -1 and candidate_rank > 1:
                new_community = community_candidate
            else:
                new_community = max(community_candidate, curr_community)

            new_community_map[uuid] = new_community

            if new_community != curr_community:
                no_change = False

        community_map = new_community_map

        if no_change:
            break
    else:
        run_log.warning("label_propagation stopped at the %d-iteration cap without converging", max_iterations)

    community_cluster_map = defaultdict(list)
    for uuid, community in community_map.items():
        community_cluster_map[community].append(uuid)

    return list(community_cluster_map.values())


community_operations.label_propagation = bounded_label_propagation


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


def session_to_text(session):
    return "\n".join(
        f'{turn["role"]}: {turn["content"]}'
        for turn in session
    )


# 回复不合格时同一请求最多重发几次；json_object 模式下 schema 写在提示词里，模型偶尔照抄 schema 结构作答
FORMAT_RETRIES = int(os.getenv("GRAPHITI_FORMAT_RETRIES", "3"))
SCHEMA_KEYWORDS = {"properties", "title", "type", "description", "required", "$defs", "items", "anyOf"}


def format_problem(result, response_model):
    if response_model is None or not isinstance(result, dict):
        return None

    echoed = (set(result) & SCHEMA_KEYWORDS) - set(response_model.model_fields)

    if echoed:
        return f"schema keywords at top level: {sorted(echoed)}"

    try:
        response_model.model_validate(result)
    except ValidationError as e:
        return f"{e.error_count()} validation errors: {e.errors()[0]['msg']} at {e.errors()[0]['loc']}"

    return None


class PromptLabeledClient(OpenAIGenericClient):
    # 给请求记录打上 Graphiti 的 prompt 名；回复不符合 response_model 时用原消息重发，重试用完仍把最后的回复交给 Graphiti
    async def generate_response(self, messages, response_model=None, *args, **kwargs):
        prompt = kwargs.get("prompt_name")

        for attempt in range(FORMAT_RETRIES + 1):
            fields = {"prompt": prompt, **({"format_retry": attempt} if attempt else {})}

            with trace_context(**fields):
                # 父类会改写传入的消息（追加 schema 与语言说明），每次发送原消息的副本
                result = await super().generate_response(
                    [m.model_copy() for m in messages], response_model, *args, **kwargs
                )

            problem = format_problem(result, response_model)

            if problem is None:
                return result

            run_log.warning("%s reply rejected (attempt %d/%d): %s", prompt, attempt + 1, FORMAT_RETRIES + 1, problem)

        return result


def create_graphiti():
    llm_config = LLMConfig(
        api_key=API_KEY,
        model=LLM_MODEL,
        small_model=LLM_MODEL,
        base_url=LLM_API_BASE,
    )

    openai_client = AsyncOpenAI(
        api_key=API_KEY,
        base_url=LLM_API_BASE,
        timeout=LLM_TIMEOUT,
        http_client=make_http_client(write_params()),
    )

    llm_client = PromptLabeledClient(
        config=llm_config,
        client=openai_client,
        structured_output_mode=STRUCTURED_OUTPUT_MODE,
    )

    embedder = OpenAIEmbedder(
        config=OpenAIEmbedderConfig(
            api_key=EMBED_API_KEY,
            embedding_model=EMBED_MODEL,
            embedding_dim=EMBED_DIM,
            base_url=EMBED_API_BASE,
        ),
        client=AsyncOpenAI(
            api_key=EMBED_API_KEY,
            base_url=EMBED_API_BASE,
            timeout=LLM_TIMEOUT,
            http_client=make_http_client(),
        ),
    )

    # 官方排序器只读第一个输出 token 的概率，源码注明要用不思考的模型；排序请求单独关闭思考
    cross_encoder = OpenAIRerankerClient(
        client=AsyncOpenAI(
            api_key=API_KEY,
            base_url=LLM_API_BASE,
            timeout=LLM_TIMEOUT,
            http_client=make_http_client(thinking_off_params()),
        ),
        config=llm_config,
    )

    return Graphiti(
        os.environ["NEO4J_URI"],
        os.environ["NEO4J_USER"],
        os.environ["NEO4J_PASSWORD"],
        llm_client=llm_client,
        embedder=embedder,
        cross_encoder=cross_encoder,
        max_coroutines=MAX_COROUTINES,
    )


def serialize_edge(edge, episode_to_session, rank=None, score=None):
    episode_uuids = getattr(edge, "episodes", []) or []

    result = {
        "uuid": edge.uuid,
        "fact": edge.fact,
        "source_node_uuid": edge.source_node_uuid,
        "target_node_uuid": edge.target_node_uuid,
        "valid_at": edge.valid_at.isoformat() if edge.valid_at else None,
        "invalid_at": edge.invalid_at.isoformat() if edge.invalid_at else None,
        "episode_uuids": episode_uuids,
        "source_session_ids": [
            episode_to_session[eid]
            for eid in episode_uuids
            if eid in episode_to_session
        ],
        "raw": edge.model_dump(mode="json", exclude={"fact_embedding"}),
    }

    if rank is not None:
        result["rank"] = rank

    if score is not None:
        result["reranker_score"] = score

    return result


def serialize_node(node, rank=None, score=None):
    result = {
        "uuid": node.uuid,
        "name": node.name,
        "raw": node.model_dump(mode="json", exclude={"name_embedding"}),
    }

    if rank is not None:
        result["rank"] = rank

    if score is not None:
        result["reranker_score"] = score

    return result


def serialize_episode(episode, episode_to_session, rank=None, score=None):
    result = {
        "uuid": episode.uuid,
        "session_id": episode_to_session.get(episode.uuid),
        "name": episode.name,
        "content": episode.content,
        "valid_at": episode.valid_at.isoformat() if episode.valid_at else None,
        "raw": episode.model_dump(mode="json"),
    }

    if rank is not None:
        result["rank"] = rank

    if score is not None:
        result["reranker_score"] = score

    return result


async def collect_candidates(graphiti, query, top_k, bfs_depth, episode_to_session, use_bfs):
    search_filter = SearchFilters()
    candidate_limit = top_k * 2

    query_vector = await graphiti.embedder.create(
        input_data=[query.replace("\n", " ")]
    )

    edge_bm25, edge_cosine, node_bm25, node_cosine, episode_bm25 = await asyncio.gather(
        edge_fulltext_search(
            graphiti.driver,
            query,
            search_filter,
            None,
            candidate_limit,
        ),
        edge_similarity_search(
            graphiti.driver,
            query_vector,
            None,
            None,
            search_filter,
            None,
            candidate_limit,
            DEFAULT_MIN_SCORE,
        ),
        node_fulltext_search(
            graphiti.driver,
            query,
            search_filter,
            None,
            candidate_limit,
        ),
        node_similarity_search(
            graphiti.driver,
            query_vector,
            search_filter,
            None,
            candidate_limit,
            DEFAULT_MIN_SCORE,
        ),
        episode_fulltext_search(
            graphiti.driver,
            query,
            search_filter,
            None,
            candidate_limit,
        ),
    )

    edge_origins = list(dict.fromkeys(
        edge.source_node_uuid
        for edge in [*edge_bm25, *edge_cosine]
    ))

    node_origins = list(dict.fromkeys(
        node.uuid
        for node in [*node_bm25, *node_cosine]
    ))

    edge_bfs, node_bfs = [], []

    if use_bfs:
        edge_bfs, node_bfs = await asyncio.gather(
            edge_bfs_search(
                graphiti.driver,
                edge_origins,
                bfs_depth,
                search_filter,
                None,
                candidate_limit,
            ),
            node_bfs_search(
                graphiti.driver,
                node_origins,
                search_filter,
                bfs_depth,
                None,
                candidate_limit,
            ),
        )

    trace = {
        "edges": {
            "bm25": [
                serialize_edge(edge, episode_to_session, rank=i)
                for i, edge in enumerate(edge_bm25, 1)
            ],
            "cosine": [
                serialize_edge(edge, episode_to_session, rank=i)
                for i, edge in enumerate(edge_cosine, 1)
            ],
            "bfs_origins": edge_origins,
            "bfs": [
                serialize_edge(edge, episode_to_session, rank=i)
                for i, edge in enumerate(edge_bfs, 1)
            ],
        },
        "nodes": {
            "bm25": [
                serialize_node(node, rank=i)
                for i, node in enumerate(node_bm25, 1)
            ],
            "cosine": [
                serialize_node(node, rank=i)
                for i, node in enumerate(node_cosine, 1)
            ],
            "bfs_origins": node_origins,
            "bfs": [
                serialize_node(node, rank=i)
                for i, node in enumerate(node_bfs, 1)
            ],
        },
        "episodes": {
            "bm25": [
                serialize_episode(ep, episode_to_session, rank=i)
                for i, ep in enumerate(episode_bm25, 1)
            ]
        },
    }

    return trace, edge_bfs, node_bfs


async def reconstruct_paths(
    graphiti,
    origins,
    bfs_edges,
    bfs_nodes,
    final_edges,
    final_nodes,
    bfs_depth,
    path_limit,
):
    origins = list(dict.fromkeys(origins))

    targets = set()

    for edge in [*bfs_edges, *final_edges]:
        targets.add(edge.source_node_uuid)
        targets.add(edge.target_node_uuid)

    for node in [*bfs_nodes, *final_nodes]:
        targets.add(node.uuid)

    if not origins or not targets:
        return []

    # 这是按 Graphiti BFS 结果重建的图路径，不是内部隐藏 traversal log。
    query = f"""
    UNWIND $origins AS origin_uuid

    MATCH p =
        (origin {{uuid: origin_uuid}})
        -[:RELATES_TO|MENTIONS*1..{int(bfs_depth)}]->
        (target:Entity)

    WHERE target.uuid IN $targets

    RETURN
        origin_uuid,
        target.uuid AS target_uuid,
        length(p) AS depth,

        [n IN nodes(p) | {{
            uuid: n.uuid,
            name: n.name,
            labels: labels(n)
        }}] AS nodes,

        [r IN relationships(p) | {{
            type: type(r),
            uuid: r.uuid,
            fact: r.fact,
            valid_at: toString(r.valid_at),
            invalid_at: toString(r.invalid_at)
        }}] AS relationships

    ORDER BY depth
    LIMIT $path_limit
    """

    records, _, _ = await graphiti.driver.execute_query(
        query,
        origins=origins,
        targets=list(targets),
        path_limit=path_limit,
        routing_="r",
    )

    return [
        {
            "origin_uuid": row["origin_uuid"],
            "target_uuid": row["target_uuid"],
            "depth": row["depth"],
            "nodes": row["nodes"],
            "relationships": row["relationships"],
        }
        for row in records
    ]


SNAPSHOT_NODES = """
MATCH (n:Entity)
RETURN n.uuid AS uuid, n.name AS name, labels(n) AS labels, n.summary AS summary
"""

SNAPSHOT_EDGES = """
MATCH (s:Entity)-[e:RELATES_TO]->(t:Entity)
RETURN
    e.uuid AS uuid,
    s.uuid AS source_uuid,
    s.name AS source_name,
    t.uuid AS target_uuid,
    t.name AS target_name,
    e.name AS name,
    e.fact AS fact,
    e.episodes AS episodes,
    toString(e.valid_at) AS valid_at,
    toString(e.invalid_at) AS invalid_at,
    toString(e.expired_at) AS expired_at
"""


async def snapshot_graph(graphiti):
    nodes, _, _ = await graphiti.driver.execute_query(SNAPSHOT_NODES, routing_="r")
    edges, _, _ = await graphiti.driver.execute_query(SNAPSHOT_EDGES, routing_="r")

    return (
        {row["uuid"]: dict(row) for row in nodes},
        {row["uuid"]: dict(row) for row in edges},
    )


NEO4J_MISSING = re.compile(r"The (property|label|relationship type) `([^`]+)` does not exist")
SCHEMA_PROCEDURES = {
    "property": "db.propertyKeys",
    "label": "db.labels",
    "relationship type": "db.relationshipTypes",
}


COMMUNITY_STEP = "build_communities"


class DeadlineReached(Exception):
    pass


async def annotate_framework_log(graphiti, records, graph_empty_before):
    # Neo4j 的"不存在"提示分两类：本步结束时已存在 = 查询时图里还没建出来（not_built_yet）；
    # 本步结束时仍不存在 = 图建起来以后确实找不到（missing_after_step）
    wanted = set()

    for record in records:
        match = NEO4J_MISSING.search(record["message"]) if record["logger"] == "neo4j.notifications" else None

        if match:
            record["neo4j_missing"] = {"kind": match.group(1), "name": match.group(2)}
            wanted.add(match.group(1))

    existing = {}

    for kind in wanted:
        rows, _, _ = await graphiti.driver.execute_query(f"CALL {SCHEMA_PROCEDURES[kind]}()", routing_="r")
        existing[kind] = {value for row in rows for value in dict(row).values()}

    for record in records:
        info = record.get("neo4j_missing")

        if info:
            info["exists_after_step"] = info["name"] in existing[info["kind"]]
            info["graph_empty_before_step"] = graph_empty_before
            info["class"] = "not_built_yet" if info["exists_after_step"] else "missing_after_step"

    return records


def read_growth(path):
    if not path.exists():
        return []

    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


async def reconcile_episodes(graphiti, done):
    # 续跑前核对 Neo4j 与 growth：作业在一个 episode 写入后、记录前被杀时，图里会多出该 episode
    rows, _, _ = await graphiti.driver.execute_query(
        "MATCH (e:Episodic) RETURN e.uuid AS uuid, e.name AS name", routing_="r"
    )
    in_db = {row["uuid"]: row["name"] for row in rows}
    recorded = {g["episode_uuid"] for g in done.values()}
    missing = recorded - set(in_db)

    if missing:
        raise RuntimeError(f"{len(missing)} episodes in growth are not in Neo4j; cannot resume")

    for uuid, name in in_db.items():
        if uuid not in recorded:
            run_log.warning("removing episode %s (%s): in Neo4j without a growth record", name, uuid)
            await graphiti.remove_episode(uuid)


async def add_traced_episode(graphiti, growth, session_id, **episode_args):
    done = growth["done"].get(episode_args["name"])

    if done is not None:
        return SimpleNamespace(episode=SimpleNamespace(uuid=done["episode_uuid"]))

    deadline = growth["deadline"]

    if deadline and time.time() + 1.2 * growth["max_elapsed"] > deadline:
        raise DeadlineReached(f"stopped before {episode_args['name']} (step {growth['step'] + 1})")

    nodes_before, edges_before = await snapshot_graph(graphiti)
    counts_before = request_counts()
    start = time.time()

    with trace_context(phase="ingest", episode=episode_args["name"], session_id=session_id):
        result = await graphiti.add_episode(**episode_args)

    elapsed = time.time() - start
    nodes_after, edges_after = await snapshot_graph(graphiti)
    counts_after = request_counts()

    growth["step"] += 1
    append_jsonl(growth["path"], {
        "step": growth["step"],
        "episode": episode_args["name"],
        "episode_uuid": result.episode.uuid,
        "session_id": session_id,
        "reference_time": episode_args["reference_time"].isoformat(),
        "body_chars": len(episode_args["episode_body"]),
        "previous_episode_uuids": episode_args.get("previous_episode_uuids"),
        "elapsed_s": round(elapsed, 2),
        "requests": {k: counts_after[k] - counts_before[k] for k in counts_after},
        "returned": {
            "nodes": [[node.uuid, node.name] for node in result.nodes],
            "edges": [edge.uuid for edge in result.edges],
        },
        "graph_size": {"nodes": len(nodes_after), "edges": len(edges_after)},
        "nodes": diff_records(nodes_before, nodes_after),
        "edges": diff_records(edges_before, edges_after),
        "framework_log": await annotate_framework_log(graphiti, take_log_records(), not nodes_before),
    })
    growth["max_elapsed"] = max(growth["max_elapsed"], elapsed)

    return result


SNAPSHOT_COMMUNITIES = """
MATCH (c:Community)
OPTIONAL MATCH (c)-[:HAS_MEMBER]->(m:Entity)
RETURN c.uuid AS uuid, c.name AS name, c.summary AS summary, collect(m.name) AS members
"""


async def build_traced_communities(graphiti, growth):
    # 官方流程：全部 episode 写入后调用 build_communities()（README: "Call build_communities after the ingestion"）
    if COMMUNITY_STEP in growth["done"]:
        return

    counts_before = request_counts()
    start = time.time()

    with trace_context(phase="communities", episode=COMMUNITY_STEP):
        await graphiti.build_communities()

    elapsed = time.time() - start
    counts_after = request_counts()
    rows, _, _ = await graphiti.driver.execute_query(SNAPSHOT_COMMUNITIES, routing_="r")
    nodes_after, edges_after = await snapshot_graph(graphiti)

    growth["step"] += 1
    append_jsonl(growth["path"], {
        "step": growth["step"],
        "episode": COMMUNITY_STEP,
        "elapsed_s": round(elapsed, 2),
        "requests": {k: counts_after[k] - counts_before[k] for k in counts_after},
        "graph_size": {"nodes": len(nodes_after), "edges": len(edges_after), "communities": len(rows)},
        "communities": [dict(row) for row in rows],
        "framework_log": take_log_records(),
    })


def sorted_sessions(item):
    return sorted(
        zip(
            item["haystack_session_ids"],
            item["haystack_dates"],
            item["haystack_sessions"],
        ),
        key=lambda x: parse_date(x[1]),
    )


async def ingest_turns(graphiti, growth, item, assistant_chars, ctx_turns, user_facts_only):
    episode_to_session = {}
    extra = {"custom_extraction_instructions": USER_FACTS_ONLY} if user_facts_only else {}

    for session_id, session_date, session in sorted_sessions(item):
        base_time = parse_date(session_date)
        previous = []
        turn = 0

        for i, message in enumerate(session):
            if message["role"] != "user":
                continue

            body = f'user: {message["content"]}'
            reply = session[i + 1] if i + 1 < len(session) else None

            if reply is not None and reply["role"] == "assistant" and assistant_chars > 0:
                body += f'\nassistant: {reply["content"][:assistant_chars]}'

            result = await add_traced_episode(
                graphiti,
                growth,
                session_id,
                name=f"{session_id}#{turn}",
                episode_body=body,
                source=EpisodeType.message,
                source_description="LongMemEval conversation turn",
                reference_time=base_time + timedelta(seconds=turn),
                previous_episode_uuids=previous[-ctx_turns:] if ctx_turns > 0 else [],
                **extra,
            )

            episode_to_session[result.episode.uuid] = session_id
            previous.append(result.episode.uuid)
            turn += 1

    return episode_to_session


async def ingest_item(graphiti, growth, item):
    episode_to_session = {}

    for session_id, session_date, session in sorted_sessions(item):
        result = await add_traced_episode(
            graphiti,
            growth,
            session_id,
            name=session_id,
            episode_body=session_to_text(session),
            source=EpisodeType.message,
            source_description="LongMemEval conversation session",
            reference_time=parse_date(session_date),
        )

        episode_to_session[result.episode.uuid] = session_id

    return episode_to_session


async def run_item(graphiti, item, args, output):
    qid = item["question_id"]

    llm_trace_path = trace_file(output, qid, "llm")
    growth_path = trace_file(output, qid, "growth")
    previous = read_growth(growth_path) if args.resume else []

    if previous:
        # 接着上一个作业写同一题：图保留在 Neo4j 里，跳过 growth 已记录的 episode
        if [g["step"] for g in previous] != list(range(1, len(previous) + 1)):
            raise RuntimeError(f"growth steps of {qid} are not contiguous; cannot resume")

        done = {g["episode"]: g for g in previous}
        await reconcile_episodes(graphiti, {k: g for k, g in done.items() if k != COMMUNITY_STEP})
        trace_to(llm_trace_path, append=True)
        run_log.info("resume %s after step %d", qid, len(previous))
    else:
        done = {}
        await clear_data(graphiti.driver)
        trace_to(llm_trace_path)
        growth_path.parent.mkdir(parents=True, exist_ok=True)
        growth_path.write_text("", encoding="utf-8")

    take_log_records()
    growth = {
        "path": growth_path,
        "step": len(previous),
        "done": done,
        "deadline": args.deadline_epoch,
        "max_elapsed": max((g["elapsed_s"] for g in previous), default=0),
    }

    if args.ingest == "turn":
        episode_to_session = await ingest_turns(
            graphiti,
            growth,
            item,
            args.assistant_chars,
            args.ctx_turns,
            args.user_facts_only,
        )
    else:
        episode_to_session = await ingest_item(graphiti, growth, item)

    await build_traced_communities(graphiti, growth)
    all_growth = read_growth(growth_path)
    ingest_seconds = sum(g["elapsed_s"] for g in all_growth)
    ingest_requests = {
        k: sum(g["requests"][k] for g in all_growth) for k in ("chat", "embeddings")
    }
    requests_before_retrieval = request_counts()
    final_nodes_map, final_edges_map = await snapshot_graph(graphiti)
    retrieval_start = time.time()

    with trace_context(phase="retrieval"):
        return await retrieve_item(
            graphiti, item, args, episode_to_session,
            {
                "ingest_seconds": round(ingest_seconds, 1),
                "ingest_requests": ingest_requests,
                "requests_before_retrieval": requests_before_retrieval,
                "retrieval_start": retrieval_start,
                "trace_files": {"llm": str(llm_trace_path), "growth": str(growth["path"])},
                "final_graph": {
                    "nodes": list(final_nodes_map.values()),
                    "edges": list(final_edges_map.values()),
                },
            },
        )


async def retrieve_item(graphiti, item, args, episode_to_session, ingest_info):
    # 检索用 search_() 的默认配置 COMBINED_HYBRID_SEARCH_CROSS_ENCODER；候选追踪按它的默认条数与深度记录各路结果
    top_k, bfs_depth, path_limit = DEFAULT_SEARCH_LIMIT, MAX_SEARCH_DEPTH, args.path_limit

    trace, bfs_edges, bfs_nodes = await collect_candidates(
        graphiti,
        item["question"],
        top_k,
        bfs_depth,
        episode_to_session,
        True,
    )

    results = await graphiti.search_(query=item["question"])
    context = search_results_to_context_string(results)

    final_edges = [
        serialize_edge(
            edge,
            episode_to_session,
            rank=i,
            score=results.edge_reranker_scores[i - 1]
            if i - 1 < len(results.edge_reranker_scores)
            else None,
        )
        for i, edge in enumerate(results.edges, 1)
    ]

    final_nodes = [
        serialize_node(
            node,
            rank=i,
            score=results.node_reranker_scores[i - 1]
            if i - 1 < len(results.node_reranker_scores)
            else None,
        )
        for i, node in enumerate(results.nodes, 1)
    ]

    final_episodes = [
        serialize_episode(
            episode,
            episode_to_session,
            rank=i,
            score=results.episode_reranker_scores[i - 1]
            if i - 1 < len(results.episode_reranker_scores)
            else None,
        )
        for i, episode in enumerate(results.episodes, 1)
    ]

    origins = [
        *trace["edges"]["bfs_origins"],
        *trace["nodes"]["bfs_origins"],
    ]

    paths = await reconstruct_paths(
        graphiti,
        origins,
        bfs_edges,
        bfs_nodes,
        results.edges,
        results.nodes,
        bfs_depth,
        path_limit,
    )

    return {
        "question_id": item["question_id"],
        "question_type": item["question_type"],
        "question": item["question"],
        "answer": item["answer"],
        "question_date": item["question_date"],
        "answer_session_ids": item["answer_session_ids"],
        "framework": "graphiti",
        "llm_model": LLM_MODEL,
        "embedding_model": EMBED_MODEL,
        "top_k": top_k,
        "bfs_depth": bfs_depth,
        "run_config": {
            "ingest": args.ingest,
            "assistant_chars": args.assistant_chars if args.ingest == "turn" else None,
            "ctx_turns": args.ctx_turns if args.ingest == "turn" else None,
            "user_facts_only": args.user_facts_only if args.ingest == "turn" else None,
            "search_config": "COMBINED_HYBRID_SEARCH_CROSS_ENCODER (search_ default)",
            "context_builder": "search_results_to_context_string",
            "communities": "build_communities() after ingestion; label_propagation capped per getzep/graphiti PR #1356",
            "n_episodes": len(episode_to_session),
            "llm_backend": LLM_BACKEND,
            "structured_output_mode": STRUCTURED_OUTPUT_MODE,
            "format_retries": FORMAT_RETRIES,
            "max_coroutines": graphiti.max_coroutines,
            "write_thinking": WRITE_THINKING,
            "thinking_budget": THINKING_BUDGET,
            "llm_max_tokens": graphiti.llm_client.max_tokens,
            "max_tokens_added_for_thinking": THINKING_BUDGET,
            "llm_temperature": graphiti.llm_client.temperature,
            "graphiti_core_version": version("graphiti-core"),
        },
        "timing": {
            "ingest_seconds": ingest_info["ingest_seconds"],
            "retrieval_seconds": round(time.time() - ingest_info["retrieval_start"], 1),
        },
        "requests": {
            "ingest": ingest_info["ingest_requests"],
            "retrieval": {
                k: v - ingest_info["requests_before_retrieval"][k] for k, v in request_counts().items()
            },
        },
        "trace_files": ingest_info["trace_files"],
        "final_graph": ingest_info["final_graph"],
        "retrieval": {
            "final_topk_edges": final_edges,
            "final_topk_nodes": final_nodes,
            "final_topk_episodes": final_episodes,
            "communities": [community.name for community in results.communities],
            "candidate_trace": trace,
            "reconstructed_bfs_paths": paths,
        },
        "retrieved": final_edges,
        "context": context,
        "framework_log_after_ingest": take_log_records(),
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
    stopped = False
    setup_run_log(output.parent / "run.log")
    graphiti = create_graphiti()

    try:
        await graphiti.build_indices_and_constraints()

        for i, item in enumerate(samples, 1):
            qid = item["question_id"]

            if args.resume and item_completed(output, qid):
                print(f"[{i}/{len(samples)}] skip {qid}")
                continue

            print(f"[{i}/{len(samples)}] {qid}")
            run_log.info("=== item %s (%d/%d)", qid, i, len(samples))

            try:
                result = await run_item(graphiti, item, args, output)
            except DeadlineReached as e:
                run_log.warning("item %s paused for the next job: %s", qid, e)
                stopped = True
                break
            except Exception as e:
                run_log.exception("item %s failed", qid)
                result = {
                    "question_id": qid,
                    "question_type": item.get("question_type"),
                    "question": item.get("question"),
                    "framework": "graphiti",
                    "error": repr(e),
                }

            save_item(output, result)

    finally:
        await graphiti.close()
        build_jsonl(output, samples)

    return stopped


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--input", default="samples/sample.json")
    parser.add_argument("--output", default="results/graphiti/results.jsonl")
    parser.add_argument("--path-limit", type=int, default=50)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--resume", action="store_true",
                        help="跳过已完成的题；未完成的题从 growth 记录的最后一步接着写")
    parser.add_argument("--question-ids", help="只跑这些题，逗号分隔")
    parser.add_argument("--deadline-epoch", type=float,
                        help="到这个时间点前（按最慢 episode 的 1.2 倍估算）不再开始新 episode，以退出码 3 结束")
    parser.add_argument("--ingest", choices=["session", "turn"], default="session",
                        help="session: 整段会话一次写入（原做法）；turn: 每轮用户发言单独写入")
    parser.add_argument("--assistant-chars", type=int, default=300,
                        help="turn 模式下附带的助手回复截断长度，0 表示不附带")
    parser.add_argument("--ctx-turns", type=int, default=4,
                        help="turn 模式下作为上文的同会话前几轮，0 表示不带上文")
    parser.add_argument("--user-facts-only", action="store_true",
                        help="turn 模式下传 custom_extraction_instructions，只抽取用户事实")

    if asyncio.run(main(parser.parse_args())):
        sys.exit(3)