"""Replay analysis (advisor comment #8): one model throughout (GEE logistic, exchangeable, clustered by moment),
covariates, marginal probability differences with moment-bootstrap CIs, Holm adjustment, and a simulation-based
minimum detectable effect for 100 moments.  Usage: python replay_analysis.py [judged_outputs.csv]"""
import json, sys, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import statsmodels.api as sm, statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

rng = np.random.default_rng(2026)
J = sys.argv[1] if len(sys.argv) > 1 else "judged_outputs.csv"
j = pd.read_csv(J)
mom = pd.DataFrame([json.loads(l) for l in open("../data/ag_moments.jsonl")])
cod = pd.read_excel("../data/ww_moments_coded.xlsx", sheet_name="moments_132")
mom = mom.merge(cod[["moment_id", "detectable (0/1)", "steps_since_error"]], on="moment_id", how="left")
mom["detectable"] = mom["detectable (0/1)"].astype(int)
mom["verifier"] = (mom.exposed_type == "verifier").astype(int)
mom["logctx"] = np.log(mom.exposure_prefix.str.len())
mom["steps_since"] = mom.steps_since_error.astype(float)
d = j.merge(mom[["moment_id", "verifier", "detectable", "logctx", "steps_since"]], on="moment_id")
d["condition"] = d.condition.fillna("")
d["y"] = d.judge_label.astype(int)
d["ask"] = (d.method == "ask").astype(int)
d["check"] = (d.condition == "check").astype(int)
d["later"] = (d.condition == "verifier").astype(int)
COV = "verifier + detectable + steps_since + logctx"

A = d[(d.method == "ask") | ((d.method == "in_role") & (d.condition == "baseline"))].copy()   # H2a
B = d[d.method == "in_role"].copy()                                                            # H2b, H3a, H3b


def gee(df, rhs):
    return smf.gee("y ~ " + rhs, "moment_id", df, family=sm.families.Binomial(),
                   cov_struct=sm.cov_struct.Exchangeable()).fit()


def marg(df, rhs, var, B_=1000):
    """Average marginal difference P(var=1)-P(var=0), with a moment-level cluster bootstrap CI."""
    def est(x):
        f = gee(x, rhs)
        x1 = x.copy(); x1[var] = 1; x0 = x.copy(); x0[var] = 0
        return float(f.predict(x1).mean() - f.predict(x0).mean())
    pt = est(df)
    ids = df.moment_id.unique(); bs = []
    g = {k: v for k, v in df.groupby("moment_id")}
    for _ in range(B_):
        pick = rng.choice(ids, len(ids), replace=True)
        x = pd.concat([g[k].assign(moment_id=f"{k}_{i}") for i, k in enumerate(pick)])
        try:
            v = est(x)
            if np.isfinite(v):
                bs.append(v)
        except Exception:
            pass
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return pt, lo, hi


fa = gee(A, "ask + " + COV)
fb = gee(B, "check + later + " + COV)
rows = []
for name, f, term, df_, rhs in [("H2a: direct question vs in role", fa, "ask", A, "ask + " + COV),
                                ("H2b: verifier vs peer role", fb, "verifier", B, "check + later + " + COV),
                                ("H3a: check instruction", fb, "check", B, "check + later + " + COV),
                                ("H3b: downstream-verifier notice", fb, "later", B, "check + later + " + COV)]:
    ci = np.exp(f.conf_int().loc[term])
    pt, lo, hi = marg(df_, rhs, term, B_=300)
    rows.append({"hypothesis": name, "OR": np.exp(f.params[term]), "CI_low": ci[0], "CI_high": ci[1], "p": f.pvalues[term],
                 "diff_pp": 100 * pt, "diff_lo": 100 * lo, "diff_hi": 100 * hi})
res = pd.DataFrame(rows)
p_h1 = 3.4e-31   # RQ1 LR test (content-verified sample, Firth); include H1 in the Holm family of five
holm = multipletests(list(res.p) + [p_h1], method="holm")[1]
res["p_holm"] = holm[:4]

print(f"Clusters: {A.moment_id.nunique()} moments | H2a model rows {len(A)} | H2b/H3 model rows {len(B)}")
print("Working correlation (exchangeable): H2a %.3f, H3 %.3f" % (fa.cov_struct.dep_params, fb.cov_struct.dep_params))
print("\nCovariates: verifier role, hand-coded detectability, steps since error, log context length")
print(fa.summary().tables[1]); print(fb.summary().tables[1])
print("\n", res.round(3).to_string())

# ---- minimum detectable effect by simulation (random-intercept logistic, 100 moments x 5 samples) ----
base = B[B.condition == "baseline"].y.mean()
m_rate = B.groupby("moment_id").y.mean()
sig_u = 2.0  # starting value; calibrate to observed between-moment spread
for s in np.linspace(0.5, 4.0, 15):
    u = rng.normal(0, s, 20000); p = 1 / (1 + np.exp(-(np.log(base / (1 - base)) - 0 + u)))
    if np.std(p) >= m_rate.std():
        sig_u = s; break


def sim_power(or_, within=True, nsim=200):
    hits = 0
    b0 = np.log(base / (1 - base))
    for _ in range(nsim):
        u = rng.normal(0, sig_u, 100); vr = rng.random(100) < 0.43
        rows = []
        for i in range(100):
            if within:
                for c in (0, 1):
                    p = 1 / (1 + np.exp(-(b0 + u[i] + c * np.log(or_))))
                    rows += [(i, c, int(rng.random() < p)) for _ in range(5)]
            else:
                c = int(vr[i]); p = 1 / (1 + np.exp(-(b0 + u[i] + c * np.log(or_))))
                rows += [(i, c, int(rng.random() < p)) for _ in range(15)]
        s_ = pd.DataFrame(rows, columns=["moment_id", "x", "y"])
        try:
            f = smf.gee("y ~ x", "moment_id", s_, family=sm.families.Binomial(), cov_struct=sm.cov_struct.Exchangeable()).fit()
            hits += f.pvalues["x"] < 0.05
        except Exception:
            pass
    return hits / nsim


print(f"\nSimulation: baseline {base:.3f}, between-moment SD of logit sigma_u = {sig_u:.2f}")
pw = []
for or_ in [1.25, 1.5, 1.75, 2.0, 2.5, 3.0]:
    pw.append({"OR": or_, "power_within (H3)": sim_power(or_, True), "power_between (H2b)": sim_power(or_, False)})
pw = pd.DataFrame(pw); print(pw.to_string())
with pd.ExcelWriter("replay_analysis.xlsx") as w:
    res.to_excel(w, "hypotheses", index=False); pw.to_excel(w, "power", index=False)
