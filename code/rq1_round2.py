"""Second-round advisor comments #3 (task-clustered H1 test) and #4 (OpenManus reassignment sensitivity)."""
import re
import numpy as np, pandas as pd
import statsmodels.api as sm
from scipy import stats

src = open("rq1_revision.py").read()
exec(src[: src.index("out = {}")])   # data, task ids, matched(), contrasts(), firth_logit(), design()

# ---- trace-level audit of the 30 OpenManus traces ----
aud = []
for k in d[d.mas_name == "OpenManus"].row.astype(int):
    s = traj(full[k])
    mm = re.search(r"Read prompt from task\.txt:\s*(.{20,300})", s)
    r = d[d.row == k].iloc[0]
    aud.append(dict(row=k, benchmark_field=r.bench_original, benchmark_from_identifier=r.bench_key,
                    gaia_prompt_found=bool(mm), question_start=(mm.group(1)[:90].replace("\n", " ") if mm else ""),
                    matching_magentic_rows=";".join(map(str, om_match[k])), n_matches=len(om_match[k]),
                    task_id=r.task_id))
aud = pd.DataFrame(aud)
aud.to_csv("openmanus_audit.csv", index=False)


def fit_all(m):
    m = contrasts(m)
    X = design(m, ["MetaGPT", "OpenManus"])
    X0 = pd.get_dummies(m.cell, drop_first=False, dtype=float)
    y = m.U.values
    f1 = sm.GLM(y, X, family=sm.families.Binomial()).fit()
    f0 = sm.GLM(y, X0, family=sm.families.Binomial()).fit()
    lr = 2 * (f1.llf - f0.llf)
    terms = [c for c in ["MetaGPT", "OpenManus"] if c in X.columns]
    g = pd.factorize(m.task_id)[0]
    fc = sm.GLM(y, X, family=sm.families.Binomial()).fit(cov_type="cluster", cov_kwds={"groups": g})
    b = fc.params[terms].values
    V = fc.cov_params().loc[terms, terms].values
    wald = float(b @ np.linalg.solve(V, b))
    # task-level cluster bootstrap of the LR statistic under the null (resample tasks, refit both models)
    rng = np.random.default_rng(7)
    tasks = m.task_id.unique()
    idx = {t: np.where(m.task_id.values == t)[0] for t in tasks}
    # null data: replace outcome by draws from the cell-only model fit (parametric, task-blocked)
    p0 = f0.fittedvalues.values
    boot = []
    for _ in range(999):
        pick = rng.choice(tasks, len(tasks), replace=True)
        ii = np.concatenate([idx[t] for t in pick])
        yb = rng.binomial(1, p0[ii])
        Xb, X0b = X.iloc[ii], X0.iloc[ii]
        keep = Xb.columns[Xb.sum() > 0]; keep0 = X0b.columns[X0b.sum() > 0]
        try:
            l1 = sm.GLM(yb, Xb[keep], family=sm.families.Binomial()).fit().llf
            l0 = sm.GLM(yb, X0b[keep0], family=sm.families.Binomial()).fit().llf
            boot.append(2 * (l1 - l0))
        except Exception:
            pass
    boot = np.array(boot)
    # nonparametric task-cluster bootstrap CI for MetaGPT OR
    ors = []
    for _ in range(999):
        pick = rng.choice(tasks, len(tasks), replace=True)
        ii = np.concatenate([idx[t] for t in pick])
        Xb = X.iloc[ii]; keep = Xb.columns[Xb.sum() > 0]
        try:
            ors.append(np.exp(sm.GLM(y[ii], Xb[keep], family=sm.families.Binomial()).fit().params["MetaGPT"]))
        except Exception:
            pass
    res = dict(n=len(m), cells=m.cell.nunique(), tasks=len(tasks), lr=lr, df=len(terms),
               p_lr=stats.chi2.sf(lr, len(terms)), wald=wald, p_wald=stats.chi2.sf(wald, len(terms)),
               p_boot=(1 + (boot >= lr).sum()) / (1 + len(boot)),
               or_meta=np.exp(fc.params["MetaGPT"]), ci_meta_cl=tuple(np.exp(fc.conf_int().loc["MetaGPT"])),
               ci_meta_boot=tuple(np.percentile(ors, [2.5, 97.5])))
    if "OpenManus" in terms:
        res["or_om"] = np.exp(fc.params["OpenManus"]); res["p_om_cl"] = fc.pvalues["OpenManus"]
        res["om_ref"] = "Magentic-One" if (m[m.OpenManus == 1].cell.str.startswith("GAIA").all()) else "ChatDev/MetaGPT cell"
    return res


versions = [
    ("original benchmark field", d.assign(b=d.bench_original)),
    ("trace identifier (preprocessing rule)", d.assign(b=d.bench_key)),
    ("current (OpenManus = GAIA)", d.assign(b=d.bench_verified)),
    ("identifier, excluding the 30 OpenManus traces", d[d.mas_name != "OpenManus"].assign(b=d.bench_key)),
]
rows = []
for name, dd in versions:
    r = fit_all(matched(dd, "b"))
    r["version"] = name
    rows.append(r)
out = pd.DataFrame(rows).set_index("version")
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(out.round(4).to_string())
out.to_csv("rq1_round2_sensitivity.csv")

# Holm over the five primary hypotheses, H1 using the task-clustered Wald p of the current version
cur = out.loc["current (OpenManus = GAIA)"]
P = {"H1 (task-clustered Wald)": cur.p_wald, "H2a": 0.008, "H2b": 0.725, "H3a": 0.605, "H3b": 0.102}
order = sorted(P, key=P.get); k = len(P); adj = {}; run = 0
for i, h in enumerate(order):
    run = max(run, min(1, (k - i) * P[h])); adj[h] = run
print("\nHolm:", {h: (P[h], round(adj[h], 4)) for h in P})
print("\nOpenManus audit:", len(aud), "traces;", aud.gaia_prompt_found.sum(), "contain a GAIA prompt;",
      (aud.n_matches >= 1).sum(), "match >=1 Magentic-One question;", (aud.n_matches == 1).sum(), "match exactly one")
print(aud.benchmark_field.value_counts().to_dict(), aud.benchmark_from_identifier.value_counts().to_dict())
