# Are LLMs Ready for TOON? — Code and data

This repository contains the tasks, prompts, model outputs, measurement logs, and code
needed to reproduce the results of the paper. Everything runs locally: generation uses
a local [Ollama](https://ollama.com/) server, and the evaluation and statistical
analyses only read the saved outputs, so no external API is called.

## Contents

| Path | Content |
|---|---|
| `data/tasks/` | The 300 tasks: 50 StructEval generation tasks per baseline format (task IDs 000500–000549 for JSON, 001700–001749 for XML, 001800–001849 for YAML) and the three TOON subsets, which keep the task ID and the required key paths (`raw_output_metric`) of their baseline task. |
| `data/prompts/` | Format instructions: the StructEval-style instructions for JSON, XML, and YAML, and the TOON specification (2,113 tokens) given to the base models. |
| `data/finetuning/` | The 10,000 training examples used for fine-tuning (gzip-compressed JSONL, chat format). |
| `results/base/<model>/<format>/` | Outputs of the eight base models: `raw/<task_id>.txt` (cleaned model output) and `measurements.csv` (one row per request). |
| `results/finetuned/<model>/<format>/` | Same, for the fine-tuned Gemma 3 4B and Qwen 3 4B on the 150 TOON tasks. |
| `config.py` | Models, Ollama tags, estimator constants, and metric parameters. |
| `common.py` | Parsing, key-path extraction, scoring, and energy estimation. |
| `generate.py` | Generation with AutoGen agents connected to the local Ollama server. |
| `evaluate.py` | Per-request metrics and the tables of Section 4. |
| `analysis/` | Statistical tests and the fine-tuning analyses; results are written to `analysis/out/`. |
| `finetuning/` | Fine-tuning notebooks (Unsloth QLoRA) and the Ollama Modelfiles of the fine-tuned models. |

### `measurements.csv`

| Column | Meaning |
|---|---|
| `task_id` | StructEval task ID |
| `duration_s` | Wall-clock time of the complete, non-streamed request, from the submission of the prompt to the return of the response (measured) |
| `input_tokens` | Tokens of the format instructions, $N_I$ (Qwen 3 tokenizer) |
| `output_tokens` | Tokens of the returned output, $N_T$ (Qwen 3 tokenizer) |
| `energy_kwh` | Estimated energy, $E = P_m \cdot t / 3.6\times10^6$, with $P_m = 30\,\mathrm{W} + 0.9\,\mathrm{W} \times N_m$ ($N_m$: parameters in billions) |
| `ce_kg` | Estimated emissions, $CE = E \times 0.475$ kgCO2e/kWh |
| `logged_render`, `logged_syntax`, `logged_gcs` | Render Score, Syntax Score, and GCS computed on the response at generation time |

Duration and token counts are measured; power, energy, and emissions are estimates.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate   # Python 3.11
pip install -r requirements.txt
```

## Reproducing the results from the saved outputs (no GPU needed)

```bash
python evaluate.py                     # Table 2 and per-model means (Tables 3-5)
python evaluate.py --group finetuned   # fine-tuned models
python analysis/statistics.py          # Wilcoxon tests, Holm correction, CIs, Appendix B table
python analysis/finetuning_cost.py     # Table 6: correctness and tokens per rendered output
python analysis/residual_errors.py     # parsability vs constraint satisfaction, error taxonomy
python analysis/overlap_check.py       # overlap between training data and evaluation tasks
python analysis/toon_parser_check.py   # Render Scores re-checked with the TOON parser
```

`evaluate.py` writes `per_request.csv`, `table_formats.csv` (mean and standard
deviation across the eight models, as in Table 2), and `table_models.csv` inside
`results/<group>/`. It derives EES per request, $EES = 1/(1 + CE/X_{ref})$ with
$X_{ref} = 0.001719$ kgCO2e, the gated $GCS_{env}$ (0 for unparsable outputs,
$\gamma = 0.5$), and the energy per valid output (total energy of all requests divided
by the number of parsable outputs). It also re-parses every saved output and reports
whether the recomputed scores agree with the logged ones (`--rescore` uses the
recomputed scores instead).

## Re-running the generation

1. Install Ollama and pull the models listed in `config.py` (default quantized
   checkpoints), e.g. `ollama pull gemma3:4b`. The experiments used the default
   decoding parameters and the default 4,096-token context window.
2. Start the server (`ollama serve`) and run:

```bash
python generate.py                                 # all base models and formats
python generate.py --models Gemma3-4B --formats JSON "TOON(JSON)"
python generate.py --limit 2                       # quick smoke test
python evaluate.py --group reproduction/base
```

New runs are written to `results/reproduction/`, so the published results are not
overwritten. Interrupted runs resume from the tasks already logged. Each task is sent
once per model and format, sequentially (batch size 1), without a fixed seed, so
outputs and durations will not be identical to the published ones. Durations, and
therefore energy, depend on the hardware: the published runs used a single NVIDIA RTX
A6000 (48 GB), with GPT-oss 120B partially offloaded to CPU memory.

Implementation notes:
- For Gemma 3 models (`no_system_prompt` in `config.py`) the format instructions are
  prepended to the user message instead of being sent as a system message.
- For reasoning models, the reasoning trace is not part of the returned content: it
  contributes to the measured duration but not to the token counts. A trace returned
  inline (`<think>…</think>`) is removed before the output is saved and parsed.
- Markdown code fences are removed from the responses before saving and parsing.

### Fine-tuned models

The fine-tuning notebooks in `finetuning/` replace the TOON specification in the
system message of the training data with the short instruction
`You output ONLY valid TOON. No explanations.` (10 tokens), which is also the only
format instruction given to the fine-tuned models at evaluation time. The merged models
were exported as GGUF (Q8_0); they are available at the links given in the paper. To
evaluate them, place each GGUF file next to its Modelfile and run:

```bash
ollama create gemma3-4b-toon-ft -f finetuning/modelfiles/Gemma3-4B-FT.Modelfile
ollama create qwen3-4b-toon-ft  -f finetuning/modelfiles/Qwen3-4B-FT.Modelfile
python generate.py --finetuned
python evaluate.py --group reproduction/finetuned
```

## Versions

- Tasks: StructEval, Hugging Face dataset `TIGER-Lab/StructEval`, revision `936be10`.
- TOON: instructions based on version 3.0 of the TOON specification; outputs validated
  with the Python implementation `toon_format` 0.9.0b1 (commit `6b26984`). This parser
  version does not accept the 3.0 layout of list-item objects whose first field is a
  tabular array; this layout occurs in two outputs only, both invalid under either
  version (`analysis/toon_parser_check.py`).
- Tokenizer: `Qwen/Qwen3-4B` for all token counts.

## Known issues in the published logs

- Four of the 2,400 base-model outputs were not saved correctly (missing or empty
  file): Mistral 7B XML 001749 and TOON(YAML) 001829, Qwen 3 4B XML 001746 and
  TOON(JSON) 000511. Their scores are taken from the generation-time log;
  `evaluate.py` lists them. All other scores are reproduced from the saved outputs.
- The XML key-path extraction (`common.extract_keys_xml`) is kept as used in the
  experiments; it does not match the required paths of repeated elements, so XML
  Syntax Scores are underestimated (see the paper).
