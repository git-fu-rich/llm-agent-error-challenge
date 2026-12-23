"""RQ1 revision analyses requested in the advisor's first comments (#3, #4, data-integrity)."""
import json, re
import numpy as np, pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.contingency_tables import StratifiedTable, Table2x2

pd.set_option("display.width", 220)
full = json.load(open("../data/MAD_full_dataset.json"))
d = pd.read_csv("../data/mast_rq1_clean.csv")


def traj(r):
    t = r["trace"]
    if isinstance(t, dict):
        return t.get("trajectory", "")
    try:
        return json.loads(t).get("trajectory", "")
    except Exception:
        return str(t)


N = lambda s: re.sub(r"[^a-z0-9]", "", s.lower())

# ---------------- task identifiers (for clustering) and content-verified benchmark ----------------
task = {}
for _, r in d.iterrows():
    s = traj(full[int(r.row)])
    if r.mas_name == "ChatDev":
        m = re.search(r"\*\*task_prompt\*\*:\s*(.{0,200})", s)
    elif r.mas_name == "MetaGPT":
        m = re.search(r"UserRequirement\nCONTENT:\n(.{0,200})", s)
    else:
        m = None
    task[int(r.row)] = ("PD:" + N(m.group(1))[:80]) if m else None

mg_rows = d[d.mas_name == "Magentic"].row.astype(int).tolist()
MG = {k: N(traj(full[k])) for k in mg_rows}
for k in mg_rows:
    task[k] = f"GAIA:{k}"
om_match = {}
for k in d[d.mas_name == "OpenManus"].row.astype(int):
    s = traj(full[k])
    m = re.search(r"Read prompt from task\.txt:\s*(.{20,300})", s)
    hit = []
    if m:
        q = N(m.group(1))[:50]
        hit = [j for j, t in MG.items() if q in t]
    om_match[k] = hit
    task[k] = f"GAIA:{hit[0]}" if len(hit) == 1 else f"GAIA:om{k}"
for k in d.row.astype(int):
    if task.get(k) is None:
        task[k] = f"T:{k}"
d["task_id"] = d.row.astype(int).map(task)

# benchmark versions
d["bench_original"] = d.benchmark_name
d["bench_key"] = d.benchmark_from_key                          # version used in the first draft
d["bench_verified"] = np.where(d.mas_name == "OpenManus", "GAIA", d.benchmark_from_key)
om_n = len(om_match); om_hit = sum(1 for v in om_match.values() if len(v) >= 1)

FM = {"U": "U", "FM-2.5": "FM_2_5", "FM-3.2": "FM_3_2", "FM-3.3": "FM_3_3"}
d["U_ver"] = ((d.FM_3_2 + d.FM_3_3) > 0).astype(int)
d["U_broad"] = ((d.FM_2_5 + d.FM_3_2 + d.FM_3_3 + d.FM_3_1 + d.FM_2_2) > 0).astype(int)


def matched(df, bcol):
    df = df.copy()
    df["cell"] = df[bcol] + " / " + df.llm_name
    nf = df.groupby("cell").mas_name.nunique()
    return df[df.cell.isin(nf[nf > 1].index)]


def contrasts(m):
    """Within-cell contrast indicators: MetaGPT vs ChatDev, OpenManus vs ChatDev or Magentic."""
    m = m.copy()
    m["MetaGPT"] = (m.mas_name == "MetaGPT").astype(int)
    m["OpenManus"] = (m.mas_name == "OpenManus").astype(int)
    return m


def firth_logit(y, X, maxiter=200, tol=1e-8):
    """Firth-penalised logistic regression (handles separation). Returns beta, se, loglik (penalised)."""
    X = np.asarray(X, float); y = np.asarray(y, float)
    b = np.zeros(X.shape[1])
    for _ in range(maxiter):
        p = 1 / (1 + np.exp(-X @ b)); W = p * (1 - p)
        XtWX = X.T @ (X * W[:, None])
        inv = np.linalg.inv(XtWX)
        h = np.einsum("ij,jk,ik->i", X * W[:, None] ** 0.5, inv, X * W[:, None] ** 0.5)
        U = X.T @ (y - p + h * (0.5 - p))
        step = inv @ U
        b = b + step
        if np.max(np.abs(step)) < tol:
            break
    p = 1 / (1 + np.exp(-X @ b)); W = p * (1 - p)
    XtWX = X.T @ (X * W[:, None])
    ll = np.sum(y * np.log(p) + (1 - y) * np.log(1 - p)) + 0.5 * np.linalg.slogdet(XtWX)[1]
    return b, np.sqrt(np.diag(np.linalg.inv(XtWX))), ll


def design(m, terms, interact=False):
    X = pd.get_dummies(m.cell, drop_first=False, dtype=float)
    cols = [c for c in ["MetaGPT", "OpenManus"] if c in terms and m[c].sum() > 0]
    for c in cols:
        X[c] = m[c].values
    if interact:
        for cell in sorted(m[m.MetaGPT == 1].cell.unique())[1:]:
            X["MetaGPT:" + cell] = (m.MetaGPT * (m.cell == cell)).values
    if "loglen" in terms:
        X["loglen"] = m.loglen.values
    return X


out = {}
lines = []
P = lambda *a: lines.append(" ".join(str(x) for x in a))

# ---------------- 1. benchmark-label sensitivity ----------------
P("=== 1. Benchmark labels: original vs identifier vs content-verified ===")
P(f"OpenManus traces: {om_n}; GAIA question also found in a Magentic-One trace for {om_hit}")
lab_rows = []
for name, bcol, sub in [("original field", "bench_original", d), ("trace identifier (first draft)", "bench_key", d),
                        ("content-verified (OpenManus = GAIA)", "bench_verified", d),
                        ("exclude 300 conflicting records", "bench_verified", d[~d.benchmark_label_conflict])]:
    m = contrasts(matched(sub, bcol))
    terms = ["MetaGPT", "OpenManus"]
    f = smf.logit("U ~ C(cell) + " + " + ".join([t for t in terms if m[t].sum() > 0]), data=m).fit(disp=0, method="bfgs", maxiter=2000)
    r = smf.logit("U ~ C(cell)", data=m).fit(disp=0, method="bfgs", maxiter=2000)
    dfree = sum(m[t].sum() > 0 for t in terms)
    lr = 2 * (f.llf - r.llf)
    cells = m.groupby("cell").mas_name.apply(lambda x: "/".join(sorted(x.unique()))).to_dict()
    row = {"labels": name, "n": len(m), "cells": len(cells), "LR": lr, "df": dfree, "p": stats.chi2.sf(lr, dfree),
           "OR_MetaGPT": np.exp(f.params.get("MetaGPT", np.nan)),
           "OR_OpenManus": np.exp(f.params.get("OpenManus", np.nan)) if "OpenManus" in f.params else np.nan}
    lab_rows.append(row)
    P(name, "| n =", len(m), "| cells:", cells)
lab = pd.DataFrame(lab_rows)
P(lab.round(3).to_string())

# main sample from here on: content-verified labels
m = contrasts(matched(d, "bench_verified"))
P("\nMain matched sample (content-verified):", len(m), "traces;", m.cell.nunique(), "cells;",
  m.task_id.nunique(), "distinct tasks")
P(m.groupby(["cell", "mas_name"]).U.agg(["size", "sum", "mean"]).round(3).to_string())

# ---------------- 2. cell-specific estimates ----------------
P("\n=== 2. Cell-specific odds ratios (exact conditional 95% CI; Haldane point estimate where a cell has 0 or 100%) ===")
cs = []
for cell, g in m.groupby("cell"):
    fws = sorted(g.mas_name.unique())
    ref = "ChatDev" if "ChatDev" in fws else "Magentic"
    for fw in [x for x in fws if x != ref]:
        a = g[(g.mas_name == fw)].U; b = g[(g.mas_name == ref)].U
        tab = np.array([[a.sum(), len(a) - a.sum()], [b.sum(), len(b) - b.sum()]])
        orr, p = stats.fisher_exact(tab)
        ci = stats.contingency.odds_ratio(tab, kind="conditional").confidence_interval(0.95)
        hal = ((tab[0, 0] + .5) * (tab[1, 1] + .5)) / ((tab[0, 1] + .5) * (tab[1, 0] + .5))
        cs.append({"cell": cell, "contrast": f"{fw} vs {ref}", "share_fw": a.mean(), "share_ref": b.mean(),
                   "n_fw": len(a), "n_ref": len(b), "OR_haldane": hal, "CI_low": ci.low, "CI_high": ci.high, "p_fisher": p})
cs = pd.DataFrame(cs)
P(cs.round(3).to_string())

# ---------------- 3. heterogeneity ----------------
P("\n=== 3. Heterogeneity of the MetaGPT-ChatDev effect across the 4 ProgramDev cells ===")
pdm = m[m.cell.str.startswith("ProgramDev")]
tabs = []
for cell, g in pdm.groupby("cell"):
    a = g[g.mas_name == "MetaGPT"].U; b = g[g.mas_name == "ChatDev"].U
    tabs.append(np.array([[a.sum(), len(a) - a.sum()], [b.sum(), len(b) - b.sum()]], float) + 0.5)
st = StratifiedTable(tabs)
bd = st.test_equal_odds()
P(f"Breslow-Day (Haldane-corrected): chi2 = {bd.statistic:.2f}, p = {bd.pvalue:.4f}; MH OR = {st.oddsratio_pooled:.2f}")
X0 = design(pdm, ["MetaGPT"]); X1 = design(pdm, ["MetaGPT"], interact=True)
_, _, ll0 = firth_logit(pdm.U, X0); _, _, ll1 = firth_logit(pdm.U, X1)
lr_int = 2 * (ll1 - ll0); df_int = X1.shape[1] - X0.shape[1]
P(f"Firth LR test of MetaGPT x cell interaction: chi2({df_int}) = {lr_int:.2f}, p = {stats.chi2.sf(lr_int, df_int):.4f}")
excl = pdm[pdm.cell != "ProgramDev-v2 / CodeLlama"]
tabs2 = [t for t, (c, _) in zip(tabs, pdm.groupby("cell")) if c != "ProgramDev-v2 / CodeLlama"]
bd2 = StratifiedTable(tabs2).test_equal_odds()
P(f"Without the CodeLlama cell: Breslow-Day chi2 = {bd2.statistic:.2f}, p = {bd2.pvalue:.4f}; MH OR = {StratifiedTable(tabs2).oddsratio_pooled:.2f}")

# ---------------- 4. main model, clustering, Firth, length ----------------
P("\n=== 4. Main model and sensitivity (content-verified sample) ===")
res = []
def add(label, beta, se, p, extra=""):
    for k in ["MetaGPT", "OpenManus"]:
        if k in beta:
            res.append({"model": label, "term": k, "OR": np.exp(beta[k]), "CI_low": np.exp(beta[k] - 1.96 * se[k]),
                        "CI_high": np.exp(beta[k] + 1.96 * se[k]), "p": p[k]})
f = smf.logit("U ~ C(cell) + MetaGPT + OpenManus", data=m).fit(disp=0, method="bfgs", maxiter=5000)
r = smf.logit("U ~ C(cell)", data=m).fit(disp=0, method="bfgs", maxiter=5000)
lr_main = 2 * (f.llf - r.llf)
add("(a) ML, model-based SE", f.params, f.bse, f.pvalues)
fc = smf.logit("U ~ C(cell) + MetaGPT + OpenManus", data=m).fit(disp=0, method="bfgs", maxiter=5000,
                                                               cov_type="cluster", cov_kwds={"groups": pd.factorize(m.task_id)[0]})
add("(b) ML, SE clustered by task", fc.params, fc.bse, fc.pvalues)
X = design(m, ["MetaGPT", "OpenManus"]); b, se, llf = firth_logit(m.U, X)
X0 = design(m, []); _, _, ll0 = firth_logit(m.U, X0)
bb = pd.Series(b, X.columns); ss = pd.Series(se, X.columns)
add("(c) Firth penalised", bb, ss, pd.Series(2 * stats.norm.sf(np.abs(b / se)), X.columns))
lr_firth = 2 * (llf - ll0)
fl = smf.logit("U ~ C(cell) + MetaGPT + OpenManus + loglen", data=m).fit(disp=0, method="bfgs", maxiter=5000,
                                                                        cov_type="cluster", cov_kwds={"groups": pd.factorize(m.task_id)[0]})
rl = smf.logit("U ~ C(cell) + loglen", data=m).fit(disp=0, method="bfgs", maxiter=5000)
fl_ml = smf.logit("U ~ C(cell) + MetaGPT + OpenManus + loglen", data=m).fit(disp=0, method="bfgs", maxiter=5000)
lr_len = 2 * (fl_ml.llf - rl.llf)
add("(d) + log trace length, clustered SE", fl.params, fl.bse, fl.pvalues)
Xl = design(m, ["MetaGPT", "OpenManus", "loglen"]); bl, sel, _ = firth_logit(m.U, Xl)
add("(e) + log trace length, Firth", pd.Series(bl, Xl.columns), pd.Series(sel, Xl.columns),
    pd.Series(2 * stats.norm.sf(np.abs(bl / sel)), Xl.columns))
res = pd.DataFrame(res)
P(f"LR test of framework (2 df): ML chi2 = {lr_main:.1f}, p = {stats.chi2.sf(lr_main, 2):.2g}; Firth chi2 = {lr_firth:.1f}, p = {stats.chi2.sf(lr_firth, 2):.2g}; with log length chi2 = {lr_len:.1f}, p = {stats.chi2.sf(lr_len, 2):.2g}")
P(res.round(3).to_string())
P("Separation: cells with 0% or 100% in one framework:",
  m.groupby(["cell", "mas_name"]).U.mean().loc[lambda s: (s == 0) | (s == 1)].to_dict())
P("Length overlap: log length by framework within cells")
P(m.groupby(["cell", "mas_name"]).loglen.describe()[["min", "50%", "max"]].round(2).to_string())

# ---------------- 5. per failure mode ----------------
P("\n=== 5. Per failure mode: prevalence by framework (all 1,536) and matched OR ===")
prev = d.groupby("mas_name")[["U", "FM_2_5", "FM_3_2", "FM_3_3"]].mean().round(3)
prev.loc["All"] = d[["U", "FM_2_5", "FM_3_2", "FM_3_3"]].mean().round(3)
P(prev.to_string())
fm_rows = []
for lab_, col in [("Composite U", "U"), ("FM-2.5 only", "FM_2_5"), ("FM-3.2 only", "FM_3_2"), ("FM-3.3 only", "FM_3_3"),
                  ("FM-3.2 or 3.3", "U_ver"), ("Broader (+3.1, 2.2)", "U_broad")]:
    mm = m.copy(); mm["Y"] = mm[col].astype(int)
    Xf = design(mm, ["MetaGPT", "OpenManus"]); bf, sf, llf_ = firth_logit(mm.Y, Xf); _, _, ll0_ = firth_logit(mm.Y, design(mm, []))
    bf = pd.Series(bf, Xf.columns); sf = pd.Series(sf, Xf.columns); lrf = 2 * (llf_ - ll0_)
    fm_rows.append({"outcome": lab_, "share_all": d[col].mean(), "LR_firth": lrf, "p": stats.chi2.sf(lrf, 2),
                    "OR_MetaGPT_vs_ChatDev": np.exp(bf["MetaGPT"]),
                    "CI_M": f"[{np.exp(bf['MetaGPT']-1.96*sf['MetaGPT']):.2f}, {np.exp(bf['MetaGPT']+1.96*sf['MetaGPT']):.2f}]",
                    "OR_OpenManus_vs_Magentic": np.exp(bf["OpenManus"]),
                    "CI_O": f"[{np.exp(bf['OpenManus']-1.96*sf['OpenManus']):.2f}, {np.exp(bf['OpenManus']+1.96*sf['OpenManus']):.2f}]"})
fm = pd.DataFrame(fm_rows)
P(fm.round(3).to_string())
P("\nCorrelation among the three modes (phi), all 1,536:")
P(d[["FM_2_5", "FM_3_2", "FM_3_3"]].corr().round(2).to_string())

open("rq1_revision_results.txt", "w").write("\n".join(lines))
with pd.ExcelWriter("rq1_revision.xlsx") as w:
    lab.to_excel(w, "benchmark_labels", index=False)
    m.groupby(["cell", "mas_name"]).U.agg(traces="size", U="sum", share="mean").to_excel(w, "matched_cells")
    cs.to_excel(w, "cell_specific", index=False)
    res.to_excel(w, "main_and_sensitivity", index=False)
    prev.to_excel(w, "prevalence_by_mode")
    fm.to_excel(w, "per_mode_matched", index=False)
d[["row", "mas_name", "llm_name", "bench_original", "bench_key", "bench_verified", "task_id", "U", "FM_2_5", "FM_3_2", "FM_3_3", "loglen"]].to_csv("mast_rq1_revision_data.csv", index=False)
print("\n".join(lines))
