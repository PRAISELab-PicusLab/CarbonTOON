"""Parsing, key-path extraction, scoring, and energy estimation."""
import json
import re
import xml.etree.ElementTree as ET

import yaml
from toon_format import decode as toon_decode

import config


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------
def load_tasks(fmt):
    with open(config.TASKS_DIR / f"Text_to_{fmt}.json", encoding="utf-8") as f:
        return json.load(f)


def load_prompt(fmt):
    name = "TOON" if fmt.startswith("TOON") else fmt
    return (config.PROMPTS_DIR / f"system_prompt_{name}.txt").read_text(encoding="utf-8")


def load_results(group, model, fmt):
    """Logged measurements and scores of one model and format, as a DataFrame with
    the column names used by the analysis scripts."""
    import pandas as pd
    df = pd.read_csv(config.RESULTS_DIR / group / model / fmt / "measurements.csv", dtype={"task_id": str})
    return df.rename(columns={
        "task_id": "ID", "duration_s": "Duration", "input_tokens": "NT(Input)",
        "output_tokens": "NT", "energy_kwh": "Energy_Consumption", "ce_kg": "CO2(Orig)",
        "logged_render": "Render_Score", "logged_syntax": "Syntax_Score", "logged_gcs": "GCS",
    })


def results_dir(group, model, fmt):
    return config.RESULTS_DIR / group / model / fmt


# ---------------------------------------------------------------------------
# Response cleaning (applied before saving and parsing the output)
# ---------------------------------------------------------------------------
def clean_llm_response(response: str) -> str:
    """Remove a reasoning trace returned inline and the markdown code fences."""
    cleaned = re.sub(r"<think>.*?</think>\s*", "", response, flags=re.DOTALL)
    cleaned = cleaned.strip()
    cleaned = re.sub(r"^```(?:json|xml|yaml|toon)?\s*\n?", "", cleaned,
                     flags=re.IGNORECASE | re.MULTILINE)
    if cleaned.endswith("```"):
        cleaned = cleaned[:-3].rstrip()
    return cleaned


# ---------------------------------------------------------------------------
# Key-path extraction (StructEval-style paths: a.b[0].c, XML attributes as @attr)
# ---------------------------------------------------------------------------
def extract_keys_json(data, parent_key=""):
    keys = []
    if isinstance(data, dict):
        for k, v in data.items():
            full_key = f"{parent_key}.{k}" if parent_key else k
            keys.append(full_key)
            keys.extend(extract_keys_json(v, full_key))
    elif isinstance(data, list):
        for i, item in enumerate(data):
            full_key = f"{parent_key}[{i}]"
            keys.append(full_key)
            keys.extend(extract_keys_json(item, full_key))
    return keys


extract_keys_yaml = extract_keys_json


def extract_keys_xml(element, parent_key=""):
    # Kept exactly as used in the experiments. Known limitation (see the paper):
    # repeated child elements produce paths that do not match the required ones.
    keys = []
    current_key = f"{parent_key}.{element.tag}" if parent_key else element.tag
    keys.append(current_key)
    for attr in element.attrib:
        keys.append(f"{current_key}.@{attr}")
    if element.text and element.text.strip():
        keys.append(f"{current_key}.#text")
    tag_count = {}
    for child in element:
        tag_count[child.tag] = tag_count.get(child.tag, 0) + 1
    tag_seen = {}
    for child in element:
        tag = child.tag
        tag_seen[tag] = tag_seen.get(tag, 0)
        if tag_count[tag] > 1:
            child_key = f"{current_key}.{tag}[{tag_seen[tag]}]"
            keys.append(child_key)
            keys.extend(extract_keys_xml(child, child_key))
        else:
            keys.extend(extract_keys_xml(child, current_key))
        tag_seen[tag] += 1
    return keys


def parse_output(text, fmt):
    """Return the extracted key paths, or None if the output cannot be parsed."""
    try:
        if fmt == "JSON":
            return extract_keys_json(json.loads(text))
        if fmt == "XML":
            return extract_keys_xml(ET.fromstring(text))
        if fmt == "YAML":
            return extract_keys_yaml(yaml.safe_load(text))
        return extract_keys_json(toon_decode(text))  # TOON(*)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Scores
# ---------------------------------------------------------------------------
def correctness(text, fmt, required_paths):
    """Render Score, Syntax Score, and GCS of one output."""
    keys = parse_output(text, fmt)
    if keys is None:
        return 0, 0.0, 0.0
    syntax = len(set(keys) & set(required_paths)) / len(required_paths) if required_paths else 0.0
    gcs = config.GCS_RENDER_WEIGHT * 1 + config.GCS_SYNTAX_WEIGHT * syntax
    return 1, syntax, gcs


def power_w(params_b):
    return config.BASE_POWER_W + config.POWER_PER_BILLION_W * params_b


def energy_kwh(duration_s, params_b):
    return power_w(params_b) * duration_s / 3.6e6


def emissions_kg(energy):
    return energy * config.CARBON_INTENSITY


def ees(ce_kg):
    """Environmental Efficiency Score of one request."""
    return 1.0 / (1.0 + ce_kg / config.X_REF)


def gcs_env(gcs, ees_value, render, gamma=config.GAMMA):
    """Gated environment-aware score: 0 for unparsable outputs."""
    return (1 - gamma) * gcs + gamma * ees_value if render == 1 else 0.0
