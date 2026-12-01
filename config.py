"""Experimental configuration shared by generation, evaluation, and analysis."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TASKS_DIR = ROOT / "data" / "tasks"
PROMPTS_DIR = ROOT / "data" / "prompts"
RESULTS_DIR = ROOT / "results"

# ---------------------------------------------------------------------------
# Inference server: Ollama, through its local OpenAI-compatible endpoint.
# No external API is called; the API key is a placeholder required by the client.
# ---------------------------------------------------------------------------
OLLAMA_BASE_URL = "http://localhost:11434/v1"
OLLAMA_API_KEY = "ollama"
MAX_OUTPUT_TOKENS = 25000  # never reached in our runs

# ---------------------------------------------------------------------------
# Evaluated models.
#   tag              : Ollama model tag (default quantized checkpoint)
#   params_b         : number of parameters (billions), used by the power model
#   no_system_prompt : the format instructions are prepended to the user message
#                      instead of being sent as a system message
# ---------------------------------------------------------------------------
MODELS = {
    "GPT-oss-20B":   {"tag": "gpt-oss:20b",   "params_b": 20},
    "GPT-oss-120B":  {"tag": "gpt-oss:120b",  "params_b": 120},
    "Gemma3-4B":     {"tag": "gemma3:4b",     "params_b": 4,  "no_system_prompt": True},
    "Gemma3-12B":    {"tag": "gemma3:12b",    "params_b": 12, "no_system_prompt": True},
    "Gemma3-27B":    {"tag": "gemma3:27b",    "params_b": 27, "no_system_prompt": True},
    "Mistral-7B":    {"tag": "mistral:7b",    "params_b": 7},
    "Llama-3.3-70B": {"tag": "llama3.3:70b",  "params_b": 70},
    "Qwen3-4B":      {"tag": "qwen3:4b",      "params_b": 4},
}

# Fine-tuned models: GGUF files imported into Ollama with finetuning/modelfiles/.
FINETUNED_MODELS = {
    "Gemma3-4B-FT": {"tag": "gemma3-4b-toon-ft", "params_b": 4},
    "Qwen3-4B-FT":  {"tag": "qwen3-4b-toon-ft",  "params_b": 4},
}

BASE_FORMATS = ["JSON", "XML", "YAML"]
TOON_FORMATS = ["TOON(JSON)", "TOON(XML)", "TOON(YAML)"]
FORMATS = BASE_FORMATS + TOON_FORMATS
PAIRS = {"JSON": "TOON(JSON)", "XML": "TOON(XML)", "YAML": "TOON(YAML)"}

# Short instruction that replaces the TOON specification for the fine-tuned models
# (same text used as system message in the fine-tuning data).
FINETUNED_INSTRUCTION = "You output ONLY valid TOON. No explanations."

# Tokenizer used to count tokens for all models (common, model-independent length).
TOKENIZER = "Qwen/Qwen3-4B"

# ---------------------------------------------------------------------------
# Energy and emission estimator (Section 3.2 of the paper).
#   P_m = 30 W + 0.9 W x N_m (N_m in billions);  E = P_m * t / 3.6e6 kWh
#   CE  = E * CARBON_INTENSITY
# ---------------------------------------------------------------------------
BASE_POWER_W = 30.0
POWER_PER_BILLION_W = 0.9
CARBON_INTENSITY = 0.475  # kgCO2e/kWh, world average

# Metric parameters.
GCS_RENDER_WEIGHT = 0.2   # StructEval weights
GCS_SYNTAX_WEIGHT = 0.8
X_REF = 0.001719          # kgCO2e, external reference for EES
GAMMA = 0.5               # weight of EES in GCS_env
