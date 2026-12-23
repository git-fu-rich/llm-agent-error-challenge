"""
Linear probe, step 2: train and test the probe (runs in seconds, no GPU needed).

Question: from the model's hidden state at the end of a prefix, can a linear classifier tell whether the
annotated error is already in the prefix?

Design (thesis Section 3.5):
  - L2 logistic regression on the last-token hidden state, one probe per layer
  - 5-fold cross-validation grouped by trace (a trace never appears in both training and test folds)
  - stage-matched: AUC is computed within each cut point (step 1..4) and averaged, so the probe cannot
    win by noticing that later prefixes are longer
  - structural baseline: the same model on log length + step + whether the last speaker is Computer_terminal
  - permutation test at the best layer: labels shuffled within each step, 200 times
  - bootstrap over traces for a 95% CI of the best layer's AUC

Output: probe_results.csv (AUC per layer) and probe_summary.txt. Send both back.
"""
import json, os
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score

SEED = 2026
C = 0.01           # strength of the L2 penalty (small C = strong penalty; fixed in advance)
N_PERM = 200
N_BOOT = 1000


def stage_auc(y, p, step):
    aucs, w = [], []
    for s in np.unique(step):
        m = step == s
        if len(np.unique(y[m])) == 2:
            aucs.append(roc_auc_score(y[m], p[m]))
            w.append(m.sum())
    return float(np.average(aucs, weights=w))


def cv_predict(X, y, groups, seed=SEED):
    p = np.zeros(len(y))
    # shuffle trace order so folds are random but reproducible
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    perm = {g: i for i, g in enumerate(rng.permutation(uniq))}
    g2 = np.array([perm[g] for g in groups])
    for tr, te in GroupKFold(n_splits=5).split(X, y, g2):
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000))
        clf.fit(X[tr], y[tr])
        p[te] = clf.predict_proba(X[te])[:, 1]
    return p


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    rows = [json.loads(l) for l in open(os.path.join(here, "probe_inputs.jsonl"), encoding="utf-8")]
    d = np.load(os.path.join(here, "probe_states.npz"), allow_pickle=True)
    X, ids, model = d["X"], list(d["ids"]), str(d["model"])
    assert ids == [r["id"] for r in rows]
    y = np.array([r["label"] for r in rows])
    step = np.array([r["step"] for r in rows])
    groups = np.array([r["trace_id"] for r in rows])

    # structural baseline
    S = np.column_stack([np.log([r["n_chars"] for r in rows]), step,
                         [r["last_agent"] == "Computer_terminal" for r in rows]]).astype(float)
    base = stage_auc(y, cv_predict(S, y, groups), step)

    res = []
    for L in range(X.shape[1]):
        p = cv_predict(X[:, L, :], y, groups)
        res.append((L, stage_auc(y, p, step), roc_auc_score(y, p)))
        print(f"layer {L:2d}: stage-matched AUC {res[-1][1]:.3f}")
    best = max(res, key=lambda r: r[1])
    L = best[0]
    p_best = cv_predict(X[:, L, :], y, groups)

    # permutation test: shuffle labels within step
    rng = np.random.default_rng(SEED)
    null = []
    for i in range(N_PERM):
        yp = y.copy()
        for s in np.unique(step):
            m = np.where(step == s)[0]
            yp[m] = rng.permutation(yp[m])
        null.append(stage_auc(yp, cv_predict(X[:, L, :], yp, groups, seed=SEED + i + 1), step))
        if (i + 1) % 50 == 0:
            print(f"permutation {i+1}/{N_PERM}")
    null = np.array(null)
    p_perm = (1 + (null >= best[1]).sum()) / (1 + N_PERM)

    # bootstrap over traces (resample traces, recompute stage-matched AUC from the CV predictions)
    uniq = np.unique(groups)
    boots = []
    for _ in range(N_BOOT):
        pick = rng.choice(uniq, len(uniq), replace=True)
        idx = np.concatenate([np.where(groups == g)[0] for g in pick])
        try:
            boots.append(stage_auc(y[idx], p_best[idx], step[idx]))
        except Exception:
            pass
    lo, hi = np.percentile(boots, [2.5, 97.5])

    with open(os.path.join(here, "probe_results.csv"), "w") as f:
        f.write("layer,stage_matched_auc,pooled_auc\n")
        for r in res:
            f.write(f"{r[0]},{r[1]:.4f},{r[2]:.4f}\n")
    summary = (f"model: {model}\nprefixes: {len(y)} from {len(uniq)} traces; error present: {y.sum()}\n"
               f"structural baseline (length + step + last speaker), stage-matched AUC: {base:.3f}\n"
               f"best layer: {L} of {X.shape[1]-1}; stage-matched AUC {best[1]:.3f} "
               f"[95% CI {lo:.3f}, {hi:.3f}]\n"
               f"permutation test (labels shuffled within step, {N_PERM} times): "
               f"null mean {null.mean():.3f}, 95th pct {np.percentile(null,95):.3f}, p = {p_perm:.3f}\n"
               f"note: the best layer is chosen on the same data; the permutation test repeats this choice "
               f"only for the chosen layer, so treat p as approximate.\n")
    open(os.path.join(here, "probe_summary.txt"), "w").write(summary)
    print("\n" + summary + "Send probe_results.csv and probe_summary.txt back.")


if __name__ == "__main__":
    main()
