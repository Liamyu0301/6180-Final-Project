# analysis/official_qwen_store_stats.py — official-sample（HPC Qwen）LangMem 记忆库形态统计：条数、长度、概率/可靠性批注、删除、写入丢弃、耗时
# 用法: python analysis/official_qwen_store_stats.py <official-sample 结果目录>
# 对应文件: run_langmem.py 的 items/<qid>.json 与 <qid>.growth.jsonl

import json
import re
import statistics
import sys
from pathlib import Path

root = Path(sys.argv[1])
# 批注的判定：出现 p~0.7 / p=0.95 / p≈0.6 这类概率写法，或 unverified / unreliable 字样
PROB = re.compile(r"\bp\s*[~=≈]\s*0?\.\d|\bp\(\w")
DOUBT = re.compile(r"unverified|unreliable", re.I)


def content(value):
    while isinstance(value, dict) and "content" in value:
        value = value["content"]
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


rows = []
for item_file in sorted(root.glob("langmem-*/langmem/items/*.json")):
    item = json.load(open(item_file, encoding="utf-8"))
    qid = item["question_id"]
    if not (item_file.parents[2] / "qa" / "langmem.jsonl").exists():
        continue
    growth = [json.loads(l) for l in open(item_file.with_name(f"{qid}.growth.jsonl"), encoding="utf-8") if l.strip()]
    texts = [content(m["value"]) for m in item["all_memories"]]
    lengths = [len(t) for t in texts]
    rows.append({
        "qid": qid,
        "sessions": len(growth),
        "final": len(texts),
        "added": sum(len(g["memories"]["added"]) for g in growth),
        "changed": sum(len(g["memories"]["changed"]) for g in growth),
        "removed": sum(len(g["memories"]["removed"]) for g in growth),
        "steps_no_change": sum(not any(g["memories"].values()) for g in growth),
        "dropped_patches": sum(len(g.get("framework_log", [])) for g in growth),
        "median_chars": int(statistics.median(lengths)),
        "max_chars": max(lengths),
        "with_prob": sum(bool(PROB.search(t)) for t in texts),
        "with_doubt": sum(bool(DOUBT.search(t)) for t in texts),
        "ingest_h": round(item["timing"]["ingest_seconds"] / 3600, 2),
        "chat_requests": item["requests"]["ingest"]["chat"],
        "context_chars": len(item.get("context") or ""),
    })

keys = list(rows[0])
print("\t".join(keys))
for r in rows:
    print("\t".join(str(r[k]) for k in keys))
for k in keys[1:]:
    vals = [r[k] for r in rows]
    print(f"{k}: min {min(vals)} median {statistics.median(vals)} max {max(vals)} sum {round(sum(vals), 2)}")
