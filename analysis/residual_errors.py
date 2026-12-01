"""R1.6.a - Separate parsability gains from constraint-satisfaction gains and
classify residual TOON errors, for the base and fine-tuned 4B models.

For each model (base vs fine-tuned, Gemma 3 4B and Qwen 3 4B) over the 150 TOON
tasks it reports:
  * parsability   = share of outputs that decode as TOON (Render Score = 1);
  * constraint satisfaction among parsed outputs = mean Syntax Score | parsed,
    and the share of parsed outputs containing all required key paths;
  * a taxonomy of parse failures, assigned with the rules in classify().

Usage:  python analysis/residual_errors.py
Writes analysis/out/residual_errors_{summary,taxonomy,per_output}.csv
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import load_results, results_dir  # noqa: E402

import glob
import json
import os
import re

import pandas as pd
from toon_format import decode as toon_decode

MODELS = {
    "Gemma 3 4B (base)": ("base", "Gemma3-4B"),
    "Gemma 3 4B (FT)": ("finetuned", "Gemma3-4B-FT"),
    "Qwen 3 4B (base)": ("base", "Qwen3-4B"),
    "Qwen 3 4B (FT)": ("finetuned", "Qwen3-4B-FT"),
}
SUBSETS = ["TOON(JSON)", "TOON(XML)", "TOON(YAML)"]
OUT_DIR = str(Path(__file__).resolve().parent / "out")

CATEGORIES = [
    "Other format (JSON/XML)",
    "Brace-delimited nesting",
    "YAML-style list syntax",
    "Stray text before the object",
    "Declared array length mismatch",
    "Indentation error",
    "Other syntax error",
]


def classify(text: str, err: str) -> str:
    """Assign one failure category. Rules are applied in order; first match wins."""
    s = text.strip()
    if s.startswith(("{", "[", "<")):
        try:
            json.loads(s)
            return "Other format (JSON/XML)"
        except Exception:
            if s.startswith(("{", "<")):
                return "Other format (JSON/XML)"
    if re.search(r"\{\s*$", text, flags=re.M):
        return "Brace-delimited nesting"
    if re.search(r"Expected \d+ (items|rows|values)", err):
        return "Declared array length mismatch"
    if re.search(r"^\s*- ", text, flags=re.M):
        return "YAML-style list syntax"
    first = s.splitlines()[0] if s else ""
    if first and ":" not in first:
        return "Stray text before the object"
    if "Indent" in err:
        return "Indentation error"
    return "Other syntax error"


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    per_output = []
    for model, (group, name) in MODELS.items():
        for subset in SUBSETS:
            res = load_results(group, name, subset).set_index("ID")
            for f in sorted(glob.glob(str(results_dir(group, name, subset) / "raw" / "*.txt"))):
                tid = os.path.splitext(os.path.basename(f))[0]
                text = open(f, encoding="utf-8").read()
                try:
                    toon_decode(text)
                    parsed, cat = 1, ""
                except Exception as e:  # ToonDecodeError and anything else the decoder raises
                    parsed, cat = 0, classify(text, str(e))
                row = res.loc[tid] if tid in res.index else None
                per_output.append({
                    "model": model, "subset": subset, "task_id": tid, "parsed": parsed,
                    "render_csv": None if row is None else int(row["Render_Score"]),
                    "syntax": None if row is None else float(row["Syntax_Score"]),
                    "gcs": None if row is None else float(row["GCS"]),
                    "failure_category": cat, "file": Path(f).relative_to(Path(__file__).resolve().parents[1]).as_posix(),
                })
    df = pd.DataFrame(per_output)
    df.to_csv(f"{OUT_DIR}/residual_errors_per_output.csv", index=False)

    mismatch = (df.parsed != df.render_csv).sum()
    summary = df.groupby("model", sort=False)[df.columns].apply(lambda g: pd.Series({
        "n": len(g),
        "parsability": g.parsed.mean(),
        "syntax_given_parsed": g.loc[g.parsed == 1, "syntax"].mean(),
        "all_required_paths_given_parsed": (g.loc[g.parsed == 1, "syntax"] >= 0.999).mean(),
        "fully_correct_overall": ((g.parsed == 1) & (g.syntax >= 0.999)).mean(),
        "mean_GCS": g.gcs.mean(),
    }))
    taxonomy = (df[df.parsed == 0].groupby(["model", "failure_category"], sort=False).size()
                .unstack(fill_value=0).reindex(columns=CATEGORIES, fill_value=0))
    summary.to_csv(f"{OUT_DIR}/residual_errors_summary.csv")
    taxonomy.to_csv(f"{OUT_DIR}/residual_errors_taxonomy.csv")

    pd.set_option("display.width", 220)
    print(f"parse result disagreeing with the logged Render Score: {mismatch} of {len(df)}")
    print(summary.round(3).to_string())
    print()
    print(taxonomy.to_string())


if __name__ == "__main__":
    main()
