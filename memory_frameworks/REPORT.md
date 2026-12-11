# How LangMem writes and recalls memory when used as documented: per-question trace of the Qwen run on the cluster

Date: 2026-12-10. Data: `results/official-sample.tar.gz` (cluster jobs from 2026-12-08 to 12-10). The run is
still going; this report covers the questions answered by 2026-12-10. Chinese original: `REPORT_zh.md`.

---

## 1. Research questions

With LangMem now used the way its documentation shows:

- **Q1 Answers**: on the LongMemEval sample, which questions does LangMem + Qwen3.8-27B answer correctly end to end, and which does it miss?
- **Q2 Where it fails**: for a missed or hedged answer, where along "write → memory store → retrieval rank → context → answer" is the information lost or changed?
- **Q3 Against the earlier run**: do the failure mechanisms recorded for an earlier run (October 2026, a configuration that did not follow the documentation; that report is not in this repo) still occur?

Graphiti finished only 2 questions in this run, without communities. That is too few for these questions, so section 7 only records what was observed and does not compare it with LangMem.

## 2. Setup

| Item | Value |
|---|---|
| Framework | LangMem 0.0.30, background memory manager `create_memory_store_manager` (one of its two documented uses) |
| Writer model | Qwen/Qwen3.8-27B (vLLM on the cluster), the model's default thinking kept, capped at 8,192 tokens; no temperature sent (server default) |
| Embedding model | Qwen/Qwen3-Embedding-0.6B |
| Writes | one `manager.ainvoke` per session; the first message of each session is prefixed with `[Conversation date: …]` |
| Manager settings | `enable_deletes=True` (the default the docstring states), `query_limit` and the search limit left at the framework defaults (5 while writing, 10 at retrieval), the framework's own `instructions` and `schemas` |
| Retrieval | `manager.asearch(query=question)`; the top 10 serialized the way LangMem's own search tool returns them, inside `<memories>` |
| Answer | the same Qwen model; LongMemEval's answer prompt with one added sentence ("If the memories do not contain the information needed, say that you don't know.") |
| Judging | by hand, by the author of this report, each answer against the gold answer, with the rules of the LongMemEval judge prompts: an abstention is correct if it says the question cannot be answered; a knowledge-update answer is correct if it gives the new value, even next to the old one |

**Sample**: `samples/sample.json`, 29 questions: single-session user fact 8, multi-session aggregation 8, temporal reasoning 8, knowledge update 5. Nine are abstention questions, three in each type except knowledge update. LangMem has answered **20**:

| Type | Answered / in sample | Of which abstention |
|---|---|---|
| Single-session user fact | 8 / 8 | 3 |
| Multi-session aggregation | 7 / 8 | 2 |
| Knowledge update | 5 / 5 | 0 |
| Temporal reasoning | **0 / 8** | — |

No temporal-reasoning question has run yet; nothing in this report covers that type.

## 3. Measures

Every number is recomputed from the saved results by two scripts; nothing is counted by hand:

- `analysis/official_qwen_trace.py`: per-question trace, written to `analysis/generated/out/official_qwen/<qid>.json`.
- `analysis/official_qwen_store_stats.py`: memory-store statistics.

Definitions:

- **Evidence session / evidence turn**: the dataset's `answer_session_ids` and `has_answer` labels.
- **Evidence step**: the write step that processed an evidence session (one step per session).
- **Evidence memory**: a memory (by key) added or changed at an evidence step. This is broad: an unrelated memory changed in the same step (for example a "communication style" profile) is counted too, so the failure analysis in section 5 rests on reading each memory, not on this flag alone.
- **Evidence rank**: the rank of an evidence memory in the retrieved top 10.
- **Note on a memory**: the memory text contains a probability (`p~0.7`, `p=0.95`, `p(…)`) or the words `unverified` / `unreliable`.
- **Dropped write**: LangMem's `trustcall` logs "Could not apply patch" or "Could not find existing schema", i.e. a change the model asked for could not be applied and was dropped.

## 4. Results

### 4.1 Answers (Q1)

| Question | Type | Gold | Answer (short) | Verdict | Evidence step / steps | Evidence rank |
|---|---|---|---|---|---|---|
| 8e9d538c | single-session | 17 | 17 skeins | correct | 35/48 | 1 |
| faba32e5 | single-session | 24 hours | 24 hours | correct | 29/46 | 1, 4 |
| e47becba | single-session | Business Administration | business administration | correct | 52/53 | 3 |
| 001be529 | single-session | over a year | over a year | correct | 43/51 | 1, 2, 4 |
| c5e8278d | single-session | Johnson | Johnson | correct | 37/44 | 1, 4 |
| 0862e8bf_abs | single-session · abstention | not mentioned | I don't know | correct | 18/52 | 2, 4 |
| 15745da0_abs | single-session · abstention | not mentioned | I don't know | correct | 37/50 | 2 |
| f4f1d8a4_abs | single-session · abstention | not mentioned | I don't know | correct | 31/50 | 6 |
| 945e3d21 | knowledge update | three times a week | three times a week | correct | 4, 22 / 48 | 1, 3, 10 |
| 10e09553 | knowledge update (asks the old value) | 7 | 7 (notes the conflict with 9 on 7/22) | correct | 5, 37 / 45 | 1, 2, 6 |
| 41698283 | knowledge update | 70-200mm zoom | 70-200mm zoom | correct | 5, 45 / 45 | 1, 2, 3 |
| 6a1eabeb | knowledge update | 25:50 | "latest stated is 25:50, earlier 27:12, so uncertain" | correct (hedged) | 20, 37 / 40 | 1, 2, 10 |
| 01493427 | knowledge update | 25 | 25 (17 by August + 8 in November) | correct | 1, 28 / 47 | 1, 2, 3, 8, 9 |
| e831120c | multi-session | 3.5 weeks | 3.5 weeks | correct | 14, 24 / 47 | 1, 2, 3, 5 |
| 81507db6 | multi-session | 3 | 3 (and leaves out the one missed) | correct | 4, 11, 17, 28, 32 / 50 | 2–6 |
| gpt4_2ba83207 | multi-session | Thrive Market | Thrive Market (adds "Walmart if May only") | correct (hedged) | 31, 33, 45, 49 / 53 | 1, 2, 4 |
| a96c20ee_abs | multi-session · abstention | not mentioned | I don't know | correct | 19, 52 / 53 | 1–5 |
| ba358f49_abs | multi-session · abstention | not mentioned | I don't know | correct | 9, 37 / 48 | 1, 2 |
| **10d9b85a** | multi-session | 3 days | **1 day** | **incorrect** | 30, 40 / 44 | 10 |
| **gpt4_e05b82a6** | multi-session | 10 times | **9 times** | **incorrect** | 5, 21, 38, 43 / 46 | 1, 2 |

By type: single-session 8 of 8; knowledge update 5 of 5 (1 hedged); multi-session 5 of 7 (1 hedged). Both misses are counting questions that add up numbers from several sessions. The sample is too small for percentages.

### 4.2 The memory store (20 questions, one store each)

| Measure | Min | Median | Max |
|---|---|---|---|
| Sessions (write steps) | 40 | 48 | 53 |
| Final memories | 23 | 40 | 50 |
| Adds / changes / deletes over the run (per question) | 23 / 47 / 0 | 41 / 77 / 1 | 52 / 119 / 8 |
| Median memory length in a store (characters) | 1,390 | 3,128 | 4,865 |
| Longest memory in a store (characters) | 4,194 | 36,803 | 70,824 |
| Memories with a probability or reliability note (per question) | 1 | 35 | 47 |
| Dropped writes (per question) | 0 | 0.5 | 4 |
| Retrieved context (characters) | 21,991 | 58,593 | 149,835 |
| Write time (hours) | 1.58 | 2.48 | 4.04 |
| Model requests while writing | 40 | 49.5 | 54 |

In total, 960 sessions produced 806 adds, 1,576 changes and 30 deletes, ending with 776 memories; 651 of them carry a probability and 313 contain "unverified" or "unreliable". 3 of the 20 dropped writes happened at an evidence step (81507db6 once, e831120c twice); both questions were answered correctly. Only 2 of the 960 write steps left the store unchanged.

## 5. Tracing the misses and the hedges (Q2)

The full chain for every question is in `analysis/generated/out/official_qwen/<qid>.json`.

### 5.1 10d9b85a: written completely, lost at retrieval

- Evidence: a lecture on 4/10 (the session at step 30) and a 2-day workshop on 4/17–18 (step 40).
- Writes: both were written. The lecture went into `0d8df7f5` (a session memory about researching urban-planning resources); the workshop into `5fbdd227` (a session memory about studying feature scaling for machine learning, which says "attended a 2-day ML WORKSHOP April 17-18, 2023"). Both stayed to the end unchanged.
- Retrieval: `0d8df7f5` is 10th; `5fbdd227` is not in the top 10. Ranks 1–9 are session memories about other topics from the same day (travel, fitness, a job search…), scored 0.358–0.434; the 10th scored 0.352, 0.005–0.08 below them.
- Answer: the model saw only the lecture and answered 1 day.
- Reading: the question ("workshops, lectures, conferences in April") does not share a topic with either memory (urban planning, machine learning); the facts are side details inside them, and the vector similarity was not enough.

### 5.2 gpt4_e05b82a6: written completely, but one fact went into a very long profile memory

- Evidence: SeaWorld 3 rides (July), Xcelerator 1 (10/8), Space Mountain 3 (9/24), Mummy 3 (10/15).
- Writes:
  - SeaWorld, Space Mountain and Mummy were written into two session memories, `d2e0bb31` and `27daf673`, retrieved 1st and 2nd.
  - The Xcelerator session (step 21) added no memory; it changed `dcdce6d3`, a user profile covering "21 unrelated threads the same day", which ends at 70,458 characters, the longest in that store. Xcelerator is in it to the end.
- Retrieval: `dcdce6d3` is not in the top 10.
- Answer: 3 + 3 + 3 = 9, missing the one Xcelerator ride.

### 5.3 6a1eabeb: the hedge comes from a note written at write time

- Evidence: on 5/23 the user gives a personal best of 27:12; on 5/30 they hope to beat their personal best of 25:50.
- Writes: both evidence memories (retrieved 1st and 2nd) record the update and add a judgement: "25:50 contradicts the 27:12 reported a week earlier; an 82-second improvement in one week is unlikely … user's time figures unreliable, p=0.7; anchor on the latest stated (25:50) and re-verify if it matters".
- Answer: repeats that note: "the latest stated is 25:50, earlier 27:12, so the exact PB is uncertain".
- Reading: the answer model did not add the doubt; the writer model put it in memory.

### 5.4 gpt4_2ba83207: hedged but correct

All four stores' amounts are in the three evidence memories at ranks 1, 2 and 4. The answer gives Thrive Market ($150 "last month") and adds "Walmart if you meant May only". The addition comes from the ambiguity of "past month" in the question, not from a memory error.

## 6. Against the earlier run (Q3)

Known differences from the earlier run: deletes are on (`enable_deletes=True`), the write-time and retrieval limits are the framework defaults, no temperature is sent, sessions carry a date, retrieved memories use LangMem's own serialization, and answers are now generated end to end. The earlier run's thinking setting was not recorded. Several settings changed at once, so the table records only whether each behaviour shows up again; it does not attribute a change to any one setting.

| Behaviour recorded for the earlier run | Earlier question | This run |
|---|---|---|
| An update overwrote the whole memory and the old value was lost | 10e09553 | **Not seen**: old and new values sit in the same memory, marked as a conflict; the answer gives the old value 7 correctly |
| Old and new values split into two memories, the old one ranked above the new | 945e3d21 | **Not seen**: one memory says "3x/week (up from 2x)", ranked 1st |
| A rewrite introduced a made-up sum | 01493427 | **Not seen**: the memory says "17 as of August + 8 in November = 25". In the conversations the user does say they "scored 8 more postcards", so the sum is grounded |
| A new session's fact was written to no memory | gpt4_e05b82a6 (Xcelerator) | **Changed form**: the fact was written, but into a 70,000-character profile memory, and was still lost at retrieval |
| A side fact inside a long memory was not retrieved | 10d9b85a | **Still seen**, same mechanism (5.1) |
| Guesses about the user and judgements of their reliability | 001be529, 6a1eabeb | **Still seen, and common**: 651 of 776 final memories carry a probability; the 6a1eabeb answer is hedged because of one (5.3) |
| A degenerate loop wrote the same content hundreds of times | 10e09553 (442 memories in one store) | **Not seen**: 23–50 final memories per question |

## 7. Graphiti, as observed (2 questions, no comparison)

Both questions used Graphiti 0.32.1's default search recipe. `build_communities()` was **not called** during writing (it was added after this run), so the context has no community section.

| Question | Verdict | Write time | Write requests | Graph | Rank of edges holding the answer | Context |
|---|---|---|---|---|---|---|
| 8e9d538c | correct (17 skeins) | 6.18 h | 1,837 | 759 nodes / 1,223 edges | 1, 3, 6, 8, 9 | 119,092 characters |
| faba32e5 | correct (24 hours) | 5.63 h | 1,755 | 640 nodes / 1,119 edges | 1 | 116,102 characters |

LangMem's write times for the same two questions were 2.04 h and 1.99 h. Graphiti's writes had 5 and 3 replies cut off at the token limit; Graphiti's own JSON retry recovered all of them.

## 8. Threats to validity

- **Sample size**: 5–8 questions per type and 2 misses. Section 5 describes what happened in these questions; it says nothing about how often it happens on a larger sample.
- **One run per question**: the writer model is not deterministic, and a rerun can take a different write path. "Not seen" in section 6 means not seen in this one run.
- **No temporal reasoning**: 0 of 8; nothing is known about that type yet.
- **Judging**: one judge (the author of this report), no second judge. The two hedged answers count as correct under the LongMemEval knowledge-update rule; a stricter judge may count them wrong.
- **Answer prompt**: the LongMemEval prompt with one added sentence, not the original; whether to switch back is not decided.
- **"Evidence memory" is broad** (section 3); evidence ranks may include unrelated memories changed in the same step. Every judgement in section 5 was made by reading the memories.
- **The note count is keyword-based**: the probability pattern may miss other phrasings or count a `p=` that is not a probability. It was not checked by hand.

## 9. Reproduce

```
tar xzf results/official-sample.tar.gz -C results
python analysis/official_qwen_trace.py results/official-sample samples/sample.json analysis/generated/out/official_qwen
python analysis/official_qwen_store_stats.py results/official-sample
```

`results/official-sample/` is a copy downloaded from the cluster. It leaves out langmem-88432d0a_abs and graphiti-e47becba, which were still running, and the raw request logs.
