"""
Linear probe follow-up for the advisor's comments (#9 and the truncation comment). Runs on your Mac.
Needs, in the same folder: probe_inputs.jsonl, probe_states.npz (made earlier by probe_extract.py),
ag_moments.jsonl, and the Qwen tokenizer (already cached by the earlier run).

What it does
  1. Truncation check: how many positive prefixes lost the error when cut to the last 4,096 tokens.
  2. Nested cross-validation: the best layer is chosen INSIDE each training fold, so the reported AUC is not
     inflated by picking the layer on the same data.
  3. Text-only baselines on the SAME token-limited text, with trace-bootstrap 95% CIs.
  4. A direct paired test of probe AUC minus text AUC (trace bootstrap).
  5. Everything repeated without the prefixes whose error was cut off.

Usage:  python probe_followup.py          (about 15-30 minutes)
Output: probe_followup.txt  -> send it back.
"""
import json, os, re, time
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import roc_auc_score

SEED, C, MAX_TOKENS, N_BOOT = 2026, 0.01, 4096, 1000
here = os.path.dirname(os.path.abspath(__file__))
rows = [json.loads(l) for l in open(os.path.join(here, "probe_inputs.jsonl"), encoding="utf-8")]
d = np.load(os.path.join(here, "probe_states.npz"), allow_pickle=True)
X, model_name = d["X"], str(d["model"])
assert list(d["ids"]) == [r["id"] for r in rows]
y = np.array([r["label"] for r in rows]); step = np.array([r["step"] for r in rows])
groups = np.array([r["trace_id"] for r in rows])
mstep = {json.loads(l)["trace_id"]: json.loads(l)["mistake_step"] for l in open(os.path.join(here, "ag_moments.jsonl"))}
out = []
def P(*a):
    s = " ".join(str(x) for x in a); print(s); out.append(s)

# ---------- 1. truncation check ----------
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(model_name)
kept_text, lost = [], np.zeros(len(rows), bool)
for i, r in enumerate(rows):
    ids = tok(r["text"]).input_ids
    kept = tok.decode(ids[-MAX_TOKENS:]) if len(ids) > MAX_TOKENS else r["text"]
    kept_text.append(kept)
    if r["label"] == 1 and len(ids) > MAX_TOKENS:
        k = r["text"].find(f"[Step {mstep[r['trace_id']]}]")
        tail_tokens = len(tok(r["text"][k:]).input_ids) if k >= 0 else 0
        lost[i] = tail_tokens > MAX_TOKENS
P(f"model: {model_name}")
P(f"prefixes longer than {MAX_TOKENS} tokens: {sum(len(tok(r['text']).input_ids) > MAX_TOKENS for r in rows)} of {len(rows)}")
P(f"positive prefixes whose annotated error step was cut off by truncation: {int(lost.sum())} of {int(y.sum())}")

# ---------- helpers ----------
def stage_auc(yy, pp, ss):
    a, w = [], []
    for s in np.unique(ss):
        m = ss == s
        if len(np.unique(yy[m])) == 2:
            a.append(roc_auc_score(yy[m], pp[m])); w.append(m.sum())
    return float(np.average(a, weights=w))

def folds(idx_groups, k, seed):
    rng = np.random.default_rng(seed); u = np.unique(idx_groups)
    perm = {g: i for i, g in enumerate(rng.permutation(u))}
    return GroupKFold(n_splits=k).split(np.zeros(len(idx_groups)), groups=np.array([perm[g] for g in idx_groups]))

def fit_pred(Xtr, ytr, Xte):
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000))
    clf.fit(Xtr, ytr); return clf.predict_proba(Xte)[:, 1]

def nested_probe(mask):
    Xm, ym, sm, gm = X[mask], y[mask], step[mask], groups[mask]
    pred = np.zeros(len(ym)); chosen = []
    for tr, te in folds(gm, 5, SEED):
        best, bl = -1, None
        for L in range(Xm.shape[1]):
            inner = np.zeros(len(tr))
            for itr, ite in folds(gm[tr], 4, SEED + 1):
                inner[ite] = fit_pred(Xm[tr][itr, L], ym[tr][itr], Xm[tr][ite, L])
            a = stage_auc(ym[tr], inner, sm[tr])
            if a > best: best, bl = a, L
        chosen.append(bl)
        pred[te] = fit_pred(Xm[tr][:, bl], ym[tr], Xm[te][:, bl])
    return pred, chosen

def text_pred(texts, mask):
    t = [texts[i] for i in np.where(mask)[0]]; ym = y[mask]; gm = groups[mask]
    pred = np.zeros(len(ym))
    for tr, te in folds(gm, 5, SEED):
        v = TfidfVectorizer(min_df=2, max_features=20000, ngram_range=(1, 2), sublinear_tf=True)
        A = v.fit_transform([t[i] for i in tr]); B = v.transform([t[i] for i in te])
        pred[te] = LogisticRegression(C=1.0, max_iter=5000).fit(A, ym[tr]).predict_proba(B)[:, 1]
    return pred

def boot(ym, sm, gm, preds):
    rng = np.random.default_rng(SEED); u = np.unique(gm); res = {k: [] for k in preds}; diff = []
    idx = {g: np.where(gm == g)[0] for g in u}
    for _ in range(N_BOOT):
        pick = np.concatenate([idx[g] for g in rng.choice(u, len(u), replace=True)])
        try:
            v = {k: stage_auc(ym[pick], p[pick], sm[pick]) for k, p in preds.items()}
        except Exception:
            continue
        for k in v: res[k].append(v[k])
        diff.append(v["probe (nested)"] - v["text, full prefix"])
    return res, np.array(diff)

for label, mask in [("ALL 400 PREFIXES", np.ones(len(rows), bool)), ("EXCLUDING PREFIXES WHOSE ERROR WAS TRUNCATED", ~lost)]:
    t0 = time.time()
    P(f"\n=== {label} (n = {mask.sum()}) ===")
    pp, chosen = nested_probe(mask)
    preds = {"probe (nested)": pp,
             "text, full prefix": text_pred([r["text"] for r in rows], mask),
             "text, same 4096-token text": text_pred(kept_text, mask),
             "text, last step only": text_pred([r["text"].split("\n\n[Step ")[-1] for r in rows], mask)}
    ym, sm, gm = y[mask], step[mask], groups[mask]
    bs, diff = boot(ym, sm, gm, preds)
    P(f"layers chosen in the 5 outer folds: {chosen}")
    for k, p in preds.items():
        lo, hi = np.percentile(bs[k], [2.5, 97.5])
        P(f"{k:28s} stage-matched AUC {stage_auc(ym, p, sm):.3f}  95% CI [{lo:.3f}, {hi:.3f}]")
    lo, hi = np.percentile(diff, [2.5, 97.5])
    P(f"probe minus text (full prefix): {np.mean(diff):+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]  "
      f"one-sided bootstrap p (probe <= text) = {np.mean(diff <= 0):.3f}")
    P(f"({(time.time()-t0)/60:.1f} min)")

open(os.path.join(here, "probe_followup.txt"), "w").write("\n".join(out))
print("\nSaved probe_followup.txt. Send it back.")
