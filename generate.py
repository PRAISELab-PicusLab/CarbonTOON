"""Generate the outputs of the base or fine-tuned models with a local Ollama server.

Each task is sent once per model and format through AutoGen agents connected to
Ollama's OpenAI-compatible endpoint (no external API). For every request the script
saves the cleaned output (results/<group>/<model>/<format>/raw/<task_id>.txt) and
one row of measurements.csv:

    task_id, duration_s, input_tokens, output_tokens, energy_kwh, ce_kg,
    logged_render, logged_syntax, logged_gcs

Duration is the wall-clock time of the complete, non-streamed request, from the
submission of the prompt to the return of the response. Energy and emissions are
estimated from it (config.py). The correctness scores are computed on the in-memory
response at generation time; evaluate.py derives all other metrics.

Usage:
    python generate.py                          # all base models, all formats
    python generate.py --models Gemma3-4B Qwen3-4B --formats JSON "TOON(JSON)"
    python generate.py --finetuned              # fine-tuned models, TOON formats only

By default the outputs are written to results/reproduction/{base,finetuned}, so that
the published results in results/{base,finetuned} are not overwritten.

Interrupted runs resume from the task IDs already present in measurements.csv.
"""
import argparse
import csv
import time

import autogen
from tqdm import tqdm
from transformers import AutoTokenizer

import config
from common import clean_llm_response, correctness, emissions_kg, energy_kwh, load_prompt, load_tasks

FIELDS = ["task_id", "duration_s", "input_tokens", "output_tokens", "energy_kwh", "ce_kg",
          "logged_render", "logged_syntax", "logged_gcs"]


def make_agents(model_tag, system_message):
    llm_config = {
        "config_list": [{
            "model": model_tag,
            "base_url": config.OLLAMA_BASE_URL,
            "api_key": config.OLLAMA_API_KEY,
            "max_tokens": config.MAX_OUTPUT_TOKENS,
        }],
        "cache_seed": None,  # no response caching: every request reaches the model
    }
    assistant = autogen.AssistantAgent(name="Generation_Agent", system_message=system_message,
                                       llm_config=llm_config)
    user_proxy = autogen.UserProxyAgent(name="user_proxy", human_input_mode="NEVER",
                                        max_consecutive_auto_reply=0, code_execution_config=False)
    return assistant, user_proxy


def run(model_name, spec, formats, group, finetuned, tokenizer, limit=None):
    for fmt in formats:
        # Format instructions: the format specification for the base models,
        # the short instruction for the fine-tuned models.
        instructions = config.FINETUNED_INSTRUCTION if finetuned else load_prompt(fmt)
        input_tokens = len(tokenizer.encode(instructions, add_special_tokens=False))

        if spec.get("no_system_prompt"):
            assistant, user_proxy = make_agents(spec["tag"], "")
        else:
            assistant, user_proxy = make_agents(spec["tag"], instructions)

        out_dir = config.RESULTS_DIR / group / model_name / fmt
        (out_dir / "raw").mkdir(parents=True, exist_ok=True)
        meas_path = out_dir / "measurements.csv"
        done = set()
        if meas_path.exists():
            with open(meas_path, encoding="utf-8") as f:
                done = {r["task_id"] for r in csv.DictReader(f)}
        new_file = not meas_path.exists()

        tasks = [t for t in load_tasks(fmt) if str(t["task_id"]) not in done][:limit]
        with open(meas_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            if new_file:
                writer.writeheader()
            for task in tqdm(tasks, desc=f"{model_name} - {fmt}"):
                message = task["query"]
                if spec.get("no_system_prompt"):
                    message = f"{instructions}\n\n{message}"

                start = time.time()
                user_proxy.initiate_chat(assistant, message=message, clear_history=True, silent=True)
                answer = clean_llm_response(user_proxy.last_message(assistant)["content"] or "")
                duration = time.time() - start

                (out_dir / "raw" / f"{task['task_id']}.txt").write_text(answer, encoding="utf-8")
                output_tokens = len(tokenizer.encode(answer, add_special_tokens=False))
                energy = energy_kwh(duration, spec["params_b"])
                render, syntax, gcs = correctness(answer, fmt, task.get("raw_output_metric", []))
                writer.writerow({
                    "task_id": task["task_id"],
                    "duration_s": round(duration, 2),
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "energy_kwh": round(energy, 8),
                    "ce_kg": round(emissions_kg(energy), 8),
                    "logged_render": render,
                    "logged_syntax": round(syntax, 2),
                    "logged_gcs": round(gcs, 2),
                })
                f.flush()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--finetuned", action="store_true", help="run the fine-tuned models (TOON formats only)")
    ap.add_argument("--models", nargs="*", help="subset of model names from config.py")
    ap.add_argument("--formats", nargs="*", help="subset of formats")
    ap.add_argument("--output-group", help="results subfolder (default: reproduction/base or reproduction/finetuned, so that the published results are not overwritten)")
    ap.add_argument("--limit", type=int, help="process at most N new tasks per model and format (smoke test)")
    args = ap.parse_args()

    models = config.FINETUNED_MODELS if args.finetuned else config.MODELS
    names = args.models or list(models)
    formats = args.formats or (config.TOON_FORMATS if args.finetuned else config.FORMATS)
    group = args.output_group or ("reproduction/finetuned" if args.finetuned else "reproduction/base")

    tokenizer = AutoTokenizer.from_pretrained(config.TOKENIZER)
    for name in names:
        print(f"Generating with {name} ({models[name]['tag']})")
        run(name, models[name], formats, group, args.finetuned, tokenizer, args.limit)


if __name__ == "__main__":
    main()
