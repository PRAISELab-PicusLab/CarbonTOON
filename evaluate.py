"""Compute all per-request metrics from the saved outputs and measurements.

No model is called: the script re-parses every saved output, recomputes the Render
Score, Syntax Score and GCS against the task's required key paths, and derives the
efficiency metrics from the logged duration and token counts.

Writes, inside results/<group>/:
  per_request.csv    one row per model, format and task
  table_formats.csv  Table 2: mean (sd) across models for each format
  table_models.csv   Tables 3-5: per-model means of GCS, EES and GCS_env

Usage:
    python evaluate.py                       # published base-model results
    python evaluate.py --group finetuned     # published fine-tuned results
    python evaluate.py --group reproduction/base
"""
import argparse
import csv

import pandas as pd

import config
from common import correctness, ees, gcs_env, load_tasks


def per_request(group, models, rescore=False):
    rows = []
    for model, spec in models.items():
        for fmt in config.FORMATS:
            d = config.RESULTS_DIR / group / model / fmt
            if not (d / "measurements.csv").exists():
                continue
            required = {str(t["task_id"]): t.get("raw_output_metric", []) for t in load_tasks(fmt)}
            with open(d / "measurements.csv", encoding="utf-8") as f:
                for m in csv.DictReader(f):
                    tid = m["task_id"]
                    raw = d / "raw" / f"{tid}.txt"
                    text = raw.read_text(encoding="utf-8") if raw.exists() else ""
                    r_render, r_syntax, r_gcs = correctness(text, fmt, required[tid])
                    if rescore:
                        render, syntax, gcs = r_render, r_syntax, r_gcs
                    else:
                        render = int(m["logged_render"])
                        syntax, gcs = float(m["logged_syntax"]), float(m["logged_gcs"])
                    ce = float(m["ce_kg"])
                    e = ees(ce)
                    rows.append({
                        "model": model, "format": fmt, "task_id": tid,
                        "raw_output_saved": int(raw.exists() and text != ""),
                        "rescore_agrees": int(r_render == int(m["logged_render"])
                                              and abs(r_syntax - float(m["logged_syntax"])) < 0.006),
                        "input_tokens": int(m["input_tokens"]),
                        "duration_s": float(m["duration_s"]),
                        "output_tokens": int(m["output_tokens"]),
                        "energy_wh": float(m["energy_kwh"]) * 1000,
                        "ce_kg": ce,
                        "render": render, "syntax": syntax, "gcs": gcs,
                        "ees": e, "gcs_env": gcs_env(gcs, e, render),
                    })
    return pd.DataFrame(rows)


def model_level(df):
    g = df.groupby(["model", "format"])
    m = g[["input_tokens", "duration_s", "output_tokens", "energy_wh", "ce_kg",
           "render", "syntax", "gcs", "ees", "gcs_env"]].mean()
    # energy per valid output: total energy of all requests / number of parsable outputs
    m["energy_per_valid_wh"] = g["energy_wh"].sum() / g["render"].sum()
    return m.reset_index()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--group", default="base")
    ap.add_argument("--rescore", action="store_true",
                    help="use the scores recomputed from the saved outputs instead of the logged ones")
    args = ap.parse_args()
    models = config.FINETUNED_MODELS if "finetuned" in args.group else config.MODELS

    df = per_request(args.group, models, args.rescore)
    out = config.RESULTS_DIR / args.group
    df.to_csv(out / "per_request.csv", index=False)

    ml = model_level(df)
    ml.to_csv(out / "table_models.csv", index=False)

    metrics = ["input_tokens", "duration_s", "output_tokens", "energy_wh", "ce_kg", "render",
               "syntax", "gcs", "energy_per_valid_wh", "ees", "gcs_env"]
    tab = ml.groupby("format")[metrics].agg(["mean", "std"])
    order = [f for f in ["JSON", "TOON(JSON)", "XML", "TOON(XML)", "YAML", "TOON(YAML)"] if f in tab.index]
    tab = tab.loc[order]
    tab.to_csv(out / "table_formats.csv")

    pd.set_option("display.width", 200)
    print(f"{len(df)} requests, {df['raw_output_saved'].eq(0).sum()} with a missing or empty saved output")
    bad = df[df["rescore_agrees"] == 0]
    print(f"scores recomputed from the saved outputs agree with the logged ones for "
          f"{len(df) - len(bad)}/{len(df)} requests")
    if len(bad):
        print(bad[["model", "format", "task_id", "raw_output_saved"]].to_string(index=False))
    show = pd.DataFrame({f: [f"{tab.loc[f, (c, 'mean')]:.3f} ({tab.loc[f, (c, 'std')]:.3f})" for c in metrics]
                         for f in order}, index=metrics)
    print(show.to_string())


if __name__ == "__main__":
    main()
