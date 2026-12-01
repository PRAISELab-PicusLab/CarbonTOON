"""Paired Wilcoxon signed-rank tests (Section 4 and Appendix B of the paper).

Pairing unit: the task (50 pairs per model and comparison); zero differences are
excluded; Holm correction over the 24 per-model tests of each metric; aggregate
comparisons on the eight paired model means; mean differences with 95% bootstrap CIs;
Spearman correlation between model size and correctness gap; fine-tuning tests on
the 150 paired TOON tasks.

Metrics follow the revised (per-request) definitions in the manuscript:
  EES     = 1 / (1 + CO2(Orig) / X_ref),  X_ref = 0.001719 kgCO2e
  GCS_env = 0.5*GCS + 0.5*EES if Render_Score == 1 else 0
"""
import os
import sys
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, spearmanr

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import load_results  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
os.makedirs(OUT, exist_ok=True)
X_REF = 0.001719
MODELS = ["GPT-oss-20B", "GPT-oss-120B", "Gemma3-4B", "Gemma3-12B", "Gemma3-27B",
          "Mistral-7B", "Llama-3.3-70B", "Qwen3-4B"]
PARAMS = {"GPT-oss-20B": 20, "GPT-oss-120B": 120, "Gemma3-4B": 4, "Gemma3-12B": 12,
          "Gemma3-27B": 27, "Mistral-7B": 7, "Llama-3.3-70B": 70, "Qwen3-4B": 4}
FORMATS = ["JSON", "XML", "YAML"]
METRICS = ["GCS", "EES", "GCS_env", "Energy"]
RNG = np.random.default_rng(0)
B = 4000


def load(group, model, fmt):
    df = load_results(group, model, fmt)
    df["ID"] = df["ID"].str.strip().str.lstrip("0").replace("", "0")
    df["EES"] = 1.0 / (1.0 + df["CO2(Orig)"] / X_REF)
    df["GCS_env"] = np.where(df["Render_Score"] == 1, 0.5 * df["GCS"] + 0.5 * df["EES"], 0.0)
    df["Energy"] = df["Energy_Consumption"] * 1000  # Wh
    return df[["ID", "Render_Score", "GCS", "EES", "GCS_env", "Energy"]]


def pair(model, fmt):
    a = load("base", model, fmt)
    b = load("base", model, f"TOON({fmt})")
    m = a.merge(b, on="ID", suffixes=("_B", "_T"))
    assert len(m) == 50, (model, fmt, len(m))
    return m


def rank_biserial(d):
    d = d[d != 0]
    if len(d) == 0:
        return 0.0
    r = pd.Series(np.abs(d)).rank().values
    return (r[d > 0].sum() - r[d < 0].sum()) / r.sum()


def boot_ci(d, stat, b=B):
    n = len(d)
    vals = [stat(d[RNG.integers(0, n, n)]) for _ in range(b)]
    return np.percentile(vals, [2.5, 97.5])


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for k, i in enumerate(order):
        running = max(running, (len(p) - k) * p[i])
        adj[i] = min(1.0, running)
    return adj


def test(d):
    """d = TOON - baseline. Returns dict with the full reporting set."""
    n = len(d)
    nz = int((d == 0).sum())
    dn = d[d != 0]
    ties = int(len(dn) - len(np.unique(np.abs(dn))))
    out = dict(n=n, zeros=nz, n_eff=len(dn), tied_abs=ties,
               mean_diff=d.mean(), median_diff=np.median(d))
    if len(dn) == 0:
        out.update(p_wilcox=np.nan, p_pratt=np.nan, method="none")
    else:
        res = wilcoxon(d, zero_method="wilcox", alternative="two-sided", method="auto")
        out["p_wilcox"] = res.pvalue
        out["method"] = "exact" if (len(dn) <= 50 and nz == 0 and ties == 0) else "normal approx."
        out["p_pratt"] = wilcoxon(d, zero_method="pratt", method="approx").pvalue
    out["r_rb"] = rank_biserial(d)
    out["r_rb_lo"], out["r_rb_hi"] = boot_ci(d, rank_biserial)
    out["diff_lo"], out["diff_hi"] = boot_ci(d, np.mean)
    return out


# ------------------------------------------------------------ per-model tests
rows = []
pairs = {(m, f): pair(m, f) for m in MODELS for f in FORMATS}
for (m, f), df in pairs.items():
    for met in METRICS:
        d = (df[f"{met}_T"] - df[f"{met}_B"]).values
        r = test(d)
        r.update(model=m, fmt=f, metric=met,
                 mean_B=df[f"{met}_B"].mean(), mean_T=df[f"{met}_T"].mean())
        rows.append(r)
per_model = pd.DataFrame(rows)
for met in METRICS:
    idx = per_model.metric == met
    per_model.loc[idx, "p_holm"] = holm(per_model.loc[idx, "p_wilcox"].fillna(1))
per_model.to_csv(os.path.join(OUT, "wilcoxon_per_model.csv"), index=False)

pd.set_option("display.width", 250, "display.max_columns", 30, "display.max_rows", 200)
cols = ["model", "fmt", "mean_B", "mean_T", "n_eff", "zeros", "tied_abs", "method",
        "p_wilcox", "p_holm", "r_rb", "r_rb_lo", "r_rb_hi", "diff_lo", "diff_hi"]
for met in METRICS:
    print(f"\n=== Per-model Wilcoxon, metric {met} (d = TOON - baseline, n = 50 tasks) ===")
    print(per_model[per_model.metric == met][cols].round(4).to_string(index=False))

# ------------------------------------------------------------ aggregate (RQ1)
agg_rows = []
for f in FORMATS:
    allp = pd.concat([pairs[(m, f)].assign(model=m) for m in MODELS])
    for met in METRICS:
        allp["d"] = allp[f"{met}_T"] - allp[f"{met}_B"]
        pooled = test(allp["d"].values)  # as in the original manuscript: n = 400
        # model level: 8 paired model means
        mm = allp.groupby("model")[[f"{met}_B", f"{met}_T"]].mean()
        dm = (mm[f"{met}_T"] - mm[f"{met}_B"]).values
        p_model = wilcoxon(dm, method="exact").pvalue
        # task level: 50 paired task means over models
        tm = allp.groupby("ID")[[f"{met}_B", f"{met}_T"]].mean()
        dt = (tm[f"{met}_T"] - tm[f"{met}_B"]).values
        task = test(dt)
        # two-stage (models, then tasks within model) bootstrap of the mean difference
        piv = allp.pivot(index="ID", columns="model", values="d")
        arr = piv.values  # 50 x 8
        bs = []
        for _ in range(B):
            mi = RNG.integers(0, arr.shape[1], arr.shape[1])
            ti = RNG.integers(0, arr.shape[0], arr.shape[0])
            bs.append(arr[np.ix_(ti, mi)].mean())
        lo, hi = np.percentile(bs, [2.5, 97.5])
        agg_rows.append(dict(fmt=f, metric=met, mean_diff=allp["d"].mean(),
                             p_pooled400=pooled["p_wilcox"], zeros400=pooled["zeros"],
                             n_pos_models=int((dm > 0).sum()), n_neg_models=int((dm < 0).sum()),
                             p_model8_exact=p_model,
                             p_task50=task["p_wilcox"], task_method=task["method"],
                             r_rb_task=task["r_rb"], r_rb_task_lo=task["r_rb_lo"], r_rb_task_hi=task["r_rb_hi"],
                             ci2stage_lo=lo, ci2stage_hi=hi))
agg = pd.DataFrame(agg_rows)
agg.to_csv(os.path.join(OUT, "wilcoxon_aggregate.csv"), index=False)
print("\n=== Aggregate comparison: three analysis units ===")
print(agg.round(4).to_string(index=False))

# ------------------------------------------------------------ capacity (RQ2)
print("\n=== Capacity: GCS gap (baseline - TOON) per model, Spearman with log params ===")
gap = per_model[per_model.metric == "GCS"].assign(gap=lambda x: x.mean_B - x.mean_T)
gp = gap.pivot(index="model", columns="fmt", values="gap").loc[MODELS]
gp["params_B"] = [PARAMS[m] for m in gp.index]
gp["TOON_GCS_mean"] = per_model[per_model.metric == "GCS"].groupby("model").mean_T.mean()
print(gp.round(3).to_string())
for f in FORMATS:
    rho, p = spearmanr(gp["params_B"], gp[f])
    print(f"Spearman(params, gap {f}) = {rho:.3f}, p = {p:.3f} (n = 8)")
gp.to_csv(os.path.join(OUT, "capacity_gap.csv"))

# ------------------------------------------------------------ fine-tuning (RQ3)
print("\n=== Fine-tuning: base vs fine-tuned, GCS (paired by task) ===")
ft_rows = []
for base_m, ft_dir in [("Gemma3-4B", "Gemma3-4B-FT"), ("Qwen3-4B", "Qwen3-4B-FT")]:
    parts = []
    for f in FORMATS:
        a = load("base", base_m, f"TOON({f})")
        b = load("finetuned", ft_dir, f"TOON({f})")
        mm = a.merge(b, on="ID", suffixes=("_B", "_T"))
        parts.append(mm.assign(fmt=f))
        r = test((mm["GCS_T"] - mm["GCS_B"]).values)
        r.update(model=base_m, fmt=f, mean_B=mm.GCS_B.mean(), mean_T=mm.GCS_T.mean())
        ft_rows.append(r)
    allm = pd.concat(parts)
    r = test((allm["GCS_T"] - allm["GCS_B"]).values)
    r.update(model=base_m, fmt="all (150)", mean_B=allm.GCS_B.mean(), mean_T=allm.GCS_T.mean())
    ft_rows.append(r)
ft = pd.DataFrame(ft_rows)
ft.to_csv(os.path.join(OUT, "wilcoxon_finetuning.csv"), index=False)
print(ft[["model", "fmt", "n", "zeros", "tied_abs", "mean_B", "mean_T", "method", "p_wilcox",
          "r_rb", "r_rb_lo", "r_rb_hi", "diff_lo", "diff_hi"]].round(4).to_string(index=False))

# ------------------------------------------------------------ RQ3 figure marks: every base model vs each fine-tuned model
print("\n=== RQ3: base models vs fine-tuned models, GCS over 150 tasks (paired by task), Holm over 10 tests ===")
def load150(path_fn):
    return pd.concat([load(*path_fn(f)).assign(fmt=f) for f in FORMATS], ignore_index=True)
ftm = {"Gemma3-4B-FT": load150(lambda f: ("finetuned", "Gemma3-4B-FT", f"TOON({f})")),
       "Qwen3-4B-FT": load150(lambda f: ("finetuned", "Qwen3-4B-FT", f"TOON({f})"))}
rows = []
for bm in ["Gemma3-4B", "Gemma3-12B", "Gemma3-27B", "Mistral-7B", "Qwen3-4B"]:
    bd = load150(lambda f: ("base", bm, f"TOON({f})"))
    for fm, fd in ftm.items():
        mm = bd.merge(fd, on=["ID", "fmt"], suffixes=("_B", "_T"))
        r = test((mm["GCS_T"] - mm["GCS_B"]).values)
        rows.append(dict(base=bm, ft=fm, n=len(mm), zeros=r["zeros"], mean_B=mm.GCS_B.mean(),
                         mean_T=mm.GCS_T.mean(), diff=r["mean_diff"], lo=r["diff_lo"], hi=r["diff_hi"],
                         p=r["p_wilcox"]))
ftall = pd.DataFrame(rows)
ftall["p_holm"] = holm(ftall.p)
ftall.to_csv(os.path.join(OUT, "wilcoxon_finetuning_all.csv"), index=False)
print(ftall.to_string(index=False, float_format=lambda x: f"{x:.4g}"))

# ------------------------------------------------------------ exact values used in the text
print("\n=== Aggregate (model level) exact p and two-stage CIs ===")
print(agg[["fmt", "metric", "mean_diff", "n_pos_models", "n_neg_models", "p_model8_exact", "ci2stage_lo", "ci2stage_hi"]]
      .to_string(index=False, float_format=lambda x: f"{x:.4g}"))
for met in ["GCS", "EES", "GCS_env", "Energy"]:
    sub = agg[agg.metric == met]
    print(met, "Holm over 3 formats:", dict(zip(sub.fmt, np.round(holm(sub.p_model8_exact.values), 4))))

# ------------------------------------------------------------ LaTeX rows for the appendix table
NAMES = {"GPT-oss-20B": "GPT-oss 20B", "GPT-oss-120B": "GPT-oss 120B", "Gemma3-4B": "Gemma 3 4B",
         "Gemma3-12B": "Gemma 3 12B", "Gemma3-27B": "Gemma 3 27B", "Mistral-7B": "Mistral 7B",
         "Llama-3.3-70B": "Llama 3.3 70B", "Qwen3-4B": "Qwen 3 4B"}
def fp(p):
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"
def fd(x):
    return f"${x:+.3f}$".replace("+", "+").replace("-", "-")
lines = []
for m in MODELS:
    for i, f in enumerate(FORMATS):
        cells = [NAMES[m] if i == 0 else "", f]
        for met in ["GCS", "GCS_env"]:
            r = per_model[(per_model.model == m) & (per_model.fmt == f) & (per_model.metric == met)].iloc[0]
            cells += [f"${r.mean_diff:.3f}$ [${r.diff_lo:.3f}$, ${r.diff_hi:.3f}$]", str(int(r.n_eff)), fp(r.p_wilcox), fp(r.p_holm)]
        lines.append(" & ".join(cells) + r" \\")
    lines.append(r"\hline")
with open(os.path.join(OUT, "appendix_rows.tex"), "w", encoding="utf-8") as fh:
    fh.write("\n".join(lines))
print("\n".join(lines))
