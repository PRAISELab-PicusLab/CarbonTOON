"""R1.6 / R2.D8 - Inference cost of the fine-tuned models under the same protocol.

All base and fine-tuned runs were executed with Ollama on the same local
NVIDIA RTX A6000, so per-call durations are comparable. Energy and CO2 are the
per-call estimates stored in results.csv (assumed power x measured duration x
carbon intensity), i.e. *before* the proportional prompt/output allocation used
for CE. Reported per model, over the 150 TOON tasks:
  * output tokens, duration, seconds per output token;
  * estimated energy and CO2 per call;
  * energy per parsable output and per fully correct output
    (total energy spent on all attempts / number of successes);
  * the fine-tuning (training) energy and the number of parsable outputs
    after which it is amortised, where fine-tuning lowers energy per success.

Usage:  python analysis/finetuning_cost.py
Writes analysis/out/finetuning_cost.csv
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import load_results, results_dir  # noqa: E402

import os

import pandas as pd

MODELS = {
    "Gemma 3 4B (base)": ("base", "Gemma3-4B"),
    "Gemma 3 4B (FT)": ("finetuned", "Gemma3-4B-FT"),
    "Qwen 3 4B (base)": ("base", "Qwen3-4B"),
    "Qwen 3 4B (FT)": ("finetuned", "Qwen3-4B-FT"),
}
SUBSETS = ["TOON(JSON)", "TOON(XML)", "TOON(YAML)"]
OUT_DIR = str(Path(__file__).resolve().parent / "out")

# Training runs, from the Colab notebooks on Drive (train_runtime and GPU name).
# Energy is an upper bound: board TDP x wall-clock training time.
TRAINING = {
    "Gemma 3 4B (FT)": {"gpu": "A100-SXM4-40GB", "tdp_w": 400, "hours": 3851.94 / 3600},
    "Qwen 3 4B (FT)": {"gpu": "Tesla T4", "tdp_w": 70, "hours": 2 + 35 / 60 + 7 / 3600},
}
BASE_OF = {"Gemma 3 4B (FT)": "Gemma 3 4B (base)", "Qwen 3 4B (FT)": "Qwen 3 4B (base)"}
# Format-instruction tokens actually sent at evaluation time (Qwen3 tokenizer).
# Base models receive the TOON specification (2,113 tokens, stored in results.csv as
# NT(Input)); fine-tuned models only receive the short system message used in training,
# "You output ONLY valid TOON. No explanations." (10 tokens). The stored NT(Input) of
# the fine-tuned runs (2,113) is therefore overridden here.
FT_INSTRUCTION_TOKENS = 10


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    rows = []
    for model, (group, name) in MODELS.items():
        d = pd.concat(load_results(group, name, s) for s in SUBSETS)
        energy_j = d["Energy_Consumption"] * 3.6e6
        n_valid = d["Render_Score"].sum()
        nt_in = FT_INSTRUCTION_TOKENS if model in TRAINING else d["NT(Input)"]
        n_full = ((d["Render_Score"] == 1) & (d["Syntax_Score"] >= 0.999)).sum()
        rows.append({
            "model": model,
            "n": len(d),
            "output_tokens": d["NT"].mean(),
            "duration_s": d["Duration"].mean(),
            "s_per_output_token": (d["Duration"] / d["NT"]).median(),
            "energy_per_call_J": energy_j.mean(),
            "co2_per_call_g": d["CO2(Orig)"].mean() * 1e3,
            "parsability": d["Render_Score"].mean(),
            "mean_GCS": d["GCS"].mean(),
            "instruction_tokens": nt_in if model in TRAINING else int(d["NT(Input)"].iloc[0]),
            "output_tokens_per_parsable": d["NT"].sum() / n_valid,
            "instr_plus_output_tokens_per_parsable": (nt_in + d["NT"]).sum() / n_valid,
            "energy_per_parsable_J": energy_j.sum() / n_valid,
            "energy_per_fully_correct_J": energy_j.sum() / n_full if n_full else float("nan"),
        })
    df = pd.DataFrame(rows).set_index("model")

    for ft, info in TRAINING.items():
        train_j = info["tdp_w"] * info["hours"] * 3600
        saving = df.loc[BASE_OF[ft], "energy_per_parsable_J"] - df.loc[ft, "energy_per_parsable_J"]
        df.loc[ft, "training_gpu"] = info["gpu"]
        df.loc[ft, "training_hours"] = info["hours"]
        df.loc[ft, "training_energy_kWh_upper"] = train_j / 3.6e6
        df.loc[ft, "breakeven_parsable_outputs"] = train_j / saving if saving > 0 else float("nan")

    df.to_csv(f"{OUT_DIR}/finetuning_cost.csv")
    pd.set_option("display.width", 250)
    print(df.round(3).T.to_string())


if __name__ == "__main__":
    main()
