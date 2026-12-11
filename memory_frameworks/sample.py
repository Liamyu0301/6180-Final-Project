import json
from pathlib import Path

import pandas as pd


SPEC = [
    ("single-session-user", False, 5),
    ("single-session-user", True, 3),
    ("knowledge-update", False, 5),
    ("multi-session", False, 5),
    ("multi-session", True, 3),
    ("temporal-reasoning", False, 5),
    ("temporal-reasoning", True, 3),
]


def create_dataframe(data_dir):
    path = Path(data_dir) / "longmemeval_s_cleaned.json"

    with path.open(encoding="utf-8") as f:
        data = json.load(f)

    rows = [
        {
            "qid": item["question_id"],
            "type": item["question_type"],
            "is_abs": item["question_id"].endswith("_abs"),
            "question": item["question"],
            "answer": str(item["answer"]),
            "q_date": item["question_date"],
            "n_sessions": len(item["haystack_sessions"]),
            "n_evidence": len(item["answer_session_ids"]),
        }
        for item in data
    ]

    df = pd.DataFrame(rows)
    qid2item = {item["question_id"]: item for item in data}

    return df, qid2item


def create_sample(df, spec=SPEC, seed=42):
    parts = []

    for question_type, abs_only, n in spec:
        sub = df[df["type"] == question_type]

        if abs_only is not None:
            sub = sub[sub["is_abs"] == abs_only]

        if len(sub) < n:
            print(f"[warn] {question_type} abs={abs_only}: only {len(sub)} samples")

        parts.append(
            sub.sample(
                n=min(n, len(sub)),
                random_state=seed,
            )
        )

    return pd.concat(parts, ignore_index=True)


def save_sample(sample_df, qid2item, output_dir="samples"):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    qids = sample_df["qid"].tolist()
    items = [qid2item[qid] for qid in qids]

    sample_df.to_csv(output_dir / "sample_index.csv", index=False)

    with (output_dir / "sample_ids.json").open("w", encoding="utf-8") as f:
        json.dump(qids, f, ensure_ascii=False, indent=2)

    with (output_dir / "sample.json").open("w", encoding="utf-8") as f:
        json.dump(items, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    df, qid2item = create_dataframe("datasets/longmemeval")
    sample_df = create_sample(df, seed=42)

    save_sample(sample_df, qid2item)

    columns = ["qid", "type", "is_abs", "n_sessions", "n_evidence"]
    print(sample_df[columns].to_string(index=False))
    print(f"\nSaved {len(sample_df)} samples.")