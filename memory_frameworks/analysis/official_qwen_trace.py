# analysis/official_qwen_trace.py — official-sample（HPC Qwen）LangMem 逐题证据追溯：写入 → 存储 → 检索排名 → 上下文 → 回答
# 用法: python analysis/official_qwen_trace.py <official-sample 结果目录> <samples/sample.json> <输出目录>
# 对应文件: run_langmem.py 的 items/<qid>.json、<qid>.growth.jsonl 和 qa/langmem.jsonl

import json
import sys
from pathlib import Path

root, sample_path, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
dataset = {d["question_id"]: d for d in json.load(open(sample_path, encoding="utf-8"))}


def content(value):
    while isinstance(value, dict) and "content" in value:
        value = value["content"]
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


rows = []

for item_dir in sorted(root.glob("langmem-*")):
    items = item_dir / "langmem" / "items"
    qa_file = item_dir / "qa" / "langmem.jsonl"
    item_files = [p for p in items.glob("*.json")]

    if not item_files or not qa_file.exists():
        continue

    item = json.load(open(item_files[0], encoding="utf-8"))
    qid = item["question_id"]
    data = dataset[qid]
    qa = json.loads(open(qa_file, encoding="utf-8").readline())
    growth = [json.loads(l) for l in open(items / f"{qid}.growth.jsonl", encoding="utf-8") if l.strip()]

    evidence_sessions = set(data["answer_session_ids"])
    evidence_turns = [
        {"session": sid, "role": t["role"], "content": t["content"]}
        for sid, session in zip(data["haystack_session_ids"], data["haystack_sessions"])
        for t in session if t.get("has_answer")
    ]

    # 每条记忆的写入历史：哪一步新增 / 修改 / 删除
    history = {}
    for g in growth:
        for kind, entries in g["memories"].items():
            for e in entries:
                key = e.get("key") or e.get("id")
                history.setdefault(key, []).append((g["step"], kind))

    evidence_steps = [g["step"] for g in growth if g["session_id"] in evidence_sessions]
    evidence_keys = {k for k, h in history.items() if any(s in evidence_steps and kind != "removed" for s, kind in h)}
    final_keys = {m["key"] for m in item["all_memories"]}

    step_writes = []
    for g in growth:
        if g["step"] in evidence_steps:
            step_writes.append({
                "step": g["step"],
                "session_id": g["session_id"],
                "added": [{"key": e["key"], "content": content(e["value"])} for e in g["memories"]["added"]],
                "changed": [{"key": e["id"], "new": content(e["fields"]["value"]["new"]) if "value" in e["fields"] else None}
                            for e in g["memories"]["changed"]],
                "removed": [e.get("key") or e.get("id") for e in g["memories"]["removed"]],
                "framework_log": [x.get("message") for x in g.get("framework_log", [])],
            })

    evidence_fate = []
    for key in sorted(evidence_keys):
        h = history[key]
        first_evidence = min(s for s, kind in h if s in evidence_steps)
        later = [(s, kind) for s, kind in h if s > first_evidence]
        evidence_fate.append({
            "key": key,
            "history": h,
            "later_writes": later,
            "in_final_store": key in final_keys,
            "final_content": next((content(m["value"]) for m in item["all_memories"] if m["key"] == key), None),
        })

    retrieved = []
    for rank, r in enumerate(item["retrieved"], 1):
        retrieved.append({
            "rank": rank,
            "key": r["key"],
            "score": r.get("score"),
            "evidence_key": r["key"] in evidence_keys,
            "writes": history.get(r["key"], []),
            "content": content(r["value"]),
        })

    drops = [(g["step"], x.get("message", "")[:120]) for g in growth for x in g.get("framework_log", [])]

    row = {
        "question_id": qid,
        "question_type": data["question_type"],
        "is_abs": qid.endswith("_abs"),
        "question": data["question"],
        "question_date": data["question_date"],
        "gold": data["answer"],
        "hypothesis": qa["hypothesis"],
        "n_sessions": len(growth),
        "evidence_steps": evidence_steps,
        "evidence_turns": evidence_turns,
        "final_store": len(final_keys),
        "requests": item.get("requests"),
        "timing": item.get("timing"),
        "framework_drops": drops,
        "evidence_step_writes": step_writes,
        "evidence_fate": evidence_fate,
        "evidence_ranks": [r["rank"] for r in retrieved if r["evidence_key"]],
        "retrieved": retrieved,
        "context_chars": len(qa.get("context") or ""),
    }
    rows.append(row)
    json.dump(row, open(out / f"{qid}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

summary = [
    {k: r[k] for k in ("question_id", "question_type", "is_abs", "n_sessions", "evidence_steps", "final_store",
                        "evidence_ranks", "context_chars", "timing", "requests")}
    | {"evidence_keys": len(r["evidence_fate"]),
       "evidence_keys_in_final": sum(f["in_final_store"] for f in r["evidence_fate"]),
       "evidence_keys_rewritten_later": sum(bool(f["later_writes"]) for f in r["evidence_fate"]),
       "framework_drops": len(r["framework_drops"]),
       "drops_at_evidence_step": sum(s in r["evidence_steps"] for s, _ in r["framework_drops"])}
    for r in rows
]
json.dump(summary, open(out / "summary.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

for s in summary:
    print(json.dumps(s, ensure_ascii=False))
