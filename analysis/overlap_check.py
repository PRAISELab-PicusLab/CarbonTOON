"""R1.6.a - Overlap check between the fine-tuning set and the evaluation tasks.

Compares the 10,000 training examples (data/finetuning/fine_tuning_dataset.jsonl.gz)
with the 150 TOON evaluation tasks (data/tasks/Text_to_TOON(*).json) on three levels:
  1. exact match of the normalised user query;
  2. lexical near-duplicates: Jaccard similarity and containment of word 3-gram
     shingles, on the full query and on the "Task:" description alone;
  3. structural overlap: Jaccard similarity between the evaluation task's
     required key paths (raw_output_metric) and the key paths of each training
     target (decoded from TOON).

Usage:  python analysis/overlap_check.py
Writes analysis/out/overlap_per_task.csv and prints a summary.
"""
import ast
import gzip
import json
import os
import re
import sys

import pandas as pd
from toon_format import decode as toon_decode

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from common import extract_keys_json  # noqa: E402

TRAIN_PATH = os.path.join(ROOT, "data", "finetuning", "fine_tuning_dataset.jsonl.gz")
EVAL_PATHS = {
    "TOON(JSON)": os.path.join(ROOT, "data", "tasks", "Text_to_TOON(JSON).json"),
    "TOON(XML)": os.path.join(ROOT, "data", "tasks", "Text_to_TOON(XML).json"),
    "TOON(YAML)": os.path.join(ROOT, "data", "tasks", "Text_to_TOON(YAML).json"),
}
OUT_DIR = os.path.join(ROOT, "analysis", "out")
SHINGLE = 3
# Reporting thresholds (a pair above these is inspected / counted as near-duplicate).
NEAR_DUP_JACCARD = 0.5


def normalise(text: str) -> str:
    text = text.lower()
    text = re.sub(r"please output (toon|json|xml|yaml) code:?", " ", text)
    text = re.sub(r"\b(toon|json|xml|yaml)\b", " ", text)  # format names differ by construction
    text = re.sub(r"[^a-z0-9_.\[\] ]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def task_description(query: str) -> str:
    m = re.search(r"Task:\s*(.*?)(?:\n\s*\n|Feature Requirements:)", query, flags=re.S)
    return m.group(1) if m else query


def shingles(text: str, k: int = SHINGLE) -> frozenset:
    words = text.split()
    if len(words) < k:
        return frozenset([" ".join(words)])
    return frozenset(" ".join(words[i:i + k]) for i in range(len(words) - k + 1))


def jaccard(a, b) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def containment(a, b) -> float:
    """Share of a's shingles that also appear in b."""
    return len(a & b) / len(a) if a else 0.0


def strip_indices(path: str) -> str:
    return re.sub(r"\[\d+\]", "[]", path)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    # ---------- training set ----------
    train = []
    n_bad_target = 0
    with gzip.open(TRAIN_PATH, "rt", encoding="utf-8") as f:
        for i, line in enumerate(f):
            msgs = json.loads(line)["messages"]
            user = next(m["content"] for m in msgs if m["role"] == "user")
            target = next(m["content"] for m in msgs if m["role"] == "assistant")
            try:
                keys = {strip_indices(k) for k in extract_keys_json(toon_decode(target))}
            except Exception:
                keys, n_bad_target = set(), n_bad_target + 1
            q = normalise(user)
            train.append({
                "idx": i,
                "norm": q,
                "sh_q": shingles(q),
                "sh_t": shingles(normalise(task_description(user))),
                "keys": frozenset(keys),
            })
    exact_index = {}
    for t in train:
        exact_index.setdefault(t["norm"], []).append(t["idx"])

    # ---------- evaluation tasks ----------
    rows = []
    for subset, path in EVAL_PATHS.items():
        for item in json.load(open(path, encoding="utf-8")):
            q = item["query"]
            nq = normalise(q)
            sh_q, sh_t = shingles(nq), shingles(normalise(task_description(q)))
            metric = item["raw_output_metric"]
            if isinstance(metric, str):
                metric = ast.literal_eval(metric)
            ekeys = frozenset(strip_indices(k) for k in metric)

            best = {"jq": (0.0, -1), "cq": (0.0, -1), "jt": (0.0, -1), "jk": (0.0, -1)}
            for t in train:
                for name, val in (
                    ("jq", jaccard(sh_q, t["sh_q"])),
                    ("cq", containment(sh_q, t["sh_q"])),
                    ("jt", jaccard(sh_t, t["sh_t"])),
                    ("jk", jaccard(ekeys, t["keys"])),
                ):
                    if val > best[name][0]:
                        best[name] = (val, t["idx"])
            rows.append({
                "subset": subset,
                "task_id": item["task_id"],
                "exact_query_match": nq in exact_index,
                "max_query_jaccard": round(best["jq"][0], 3),
                "argmax_query_jaccard": best["jq"][1],
                "max_query_containment": round(best["cq"][0], 3),
                "max_taskdesc_jaccard": round(best["jt"][0], 3),
                "argmax_taskdesc_jaccard": best["jt"][1],
                "max_keypath_jaccard": round(best["jk"][0], 3),
                "argmax_keypath_jaccard": best["jk"][1],
                "n_eval_keypaths": len(ekeys),
            })

    df = pd.DataFrame(rows)
    df.to_csv(f"{OUT_DIR}/overlap_per_task.csv", index=False)

    # ---------- baseline: how similar are training examples to each other? ----------
    # Gives a reference scale for "high" similarity within this template-based data.
    import random
    random.seed(0)
    sample = random.sample(train, 150)
    intra = []
    for s in sample:
        intra.append(max(jaccard(s["sh_q"], t["sh_q"]) for t in train if t["idx"] != s["idx"]))

    print(f"training examples: {len(train)}  (targets not decodable as TOON: {n_bad_target})")
    print(f"evaluation tasks:  {len(df)}")
    print(f"exact query matches: {int(df.exact_query_match.sum())}")
    for col in ["max_query_jaccard", "max_query_containment", "max_taskdesc_jaccard", "max_keypath_jaccard"]:
        s = df[col]
        print(f"{col:24s} mean {s.mean():.3f}  median {s.median():.3f}  p95 {s.quantile(.95):.3f}  max {s.max():.3f}"
              f"  n>={NEAR_DUP_JACCARD}: {(s >= NEAR_DUP_JACCARD).sum()}")
    si = pd.Series(intra)
    print(f"reference: train-vs-train nearest query Jaccard  mean {si.mean():.3f}  median {si.median():.3f}  max {si.max():.3f}")
    print(f"identical key-path sets (Jaccard = 1): {(df.max_keypath_jaccard == 1).sum()}")


if __name__ == "__main__":
    main()
