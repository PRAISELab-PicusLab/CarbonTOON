"""Check TOON Render Scores against the installed toon_format parser.

1. Re-decodes every raw TOON output and compares the result with the logged
   Render Score (does the installed parser reproduce the runs?).
2. For outputs that fail, rewrites the spec-3.0 layout of list-item objects whose
   first field is a tabular array (rows indented two levels below the hyphen)
   into the older layout accepted by toon_format 0.9.0b1 (rows one level below),
   and counts how many failures become parsable.
Usage:  python analysis/toon_parser_check.py   (toon_format 0.9.0b1)
"""
import csv
import re
from pathlib import Path

from toon_format import decode

ROOT = Path(__file__).resolve().parents[1] / "results" / "base"
HYPHEN_TAB = re.compile(r"^(\s*)- [^:\[]*\[(\d+)[^\]]*\]\{[^}]*\}:\s*$")


def to_old_layout(text: str) -> str:
    lines = text.splitlines()
    out = list(lines)
    for i, line in enumerate(lines):
        m = HYPHEN_TAB.match(line)
        if not m:
            continue
        ind = len(m.group(1))
        n = int(m.group(2))
        j, done = i + 1, 0
        while j < len(lines) and done < n:
            l = lines[j]
            if l.strip() and len(l) - len(l.lstrip(" ")) == ind + 6:
                out[j] = l[2:]
                done += 1
            elif l.strip():
                break
            j += 1
    return "\n".join(out)


def ok(text: str) -> bool:
    try:
        decode(text)
        return True
    except Exception:
        return False


tot = mismatch = fails = recovered = 0
per = {}
for model_dir in sorted(p for p in ROOT.iterdir() if p.is_dir()):
    for fmt_dir in sorted(model_dir.glob("TOON*")):
        rs = {r["task_id"]: int(r["logged_render"]) for r in csv.DictReader(open(fmt_dir / "measurements.csv", encoding="utf-8"))}
        for f in sorted((fmt_dir / "raw").glob("*.txt")):
            tid = f.stem
            if tid not in rs:
                continue
            txt = f.read_text(encoding="utf-8")
            parsed = ok(txt)
            tot += 1
            if int(parsed) != rs[tid]:
                mismatch += 1
                print("MISMATCH", model_dir.name, fmt_dir.name, tid, "stored", rs[tid], "now", int(parsed))
            if not parsed:
                fails += 1
                if ok(to_old_layout(txt)):
                    recovered += 1
                    per[(model_dir.name, fmt_dir.name)] = per.get((model_dir.name, fmt_dir.name), 0) + 1

print(f"outputs {tot}  render-score mismatches {mismatch}  failures {fails}  recovered by 3.0->old layout {recovered}")
for k, v in sorted(per.items()):
    print(" ", k, v)
