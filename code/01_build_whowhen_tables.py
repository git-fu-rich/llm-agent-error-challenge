"""Build the trace-level and step-level tables and the 132 first exposure moments from Who&When.

Input : the Who&When folder from https://github.com/mingyin1/Agents_Failure_Attribution (commit d14db54, 21 June 2025)
Output: ww_traces.csv, ww_steps.csv, ww_moments.csv, ww_excluded.csv
Usage : python 01_build_whowhen_tables.py path/to/Who&When outdir [../data/whowhen_trace_id_map.csv]
        With the map, trace IDs match the IDs used in the thesis and in the other data files.
"""
import json, os, re, sys
import pandas as pd

src, out = sys.argv[1], sys.argv[2]
IDMAP = None
if len(sys.argv) > 3:
    _m = pd.read_csv(sys.argv[3])
    IDMAP = {(r.subset, r.source_file): r.trace_id for r in _m.itertuples()}
os.makedirs(out, exist_ok=True)
SUB = {"Hand-Crafted": "HC", "Algorithm-Generated": "AG"}


def parse_role(sub, h):
    """Return (agent, action, target) for one history entry."""
    if sub == "AG":
        return h.get("name") or h.get("role"), h.get("role"), ""
    r = h.get("role", "")
    m = re.match(r"^(\w+) \((.*)\)$", r)
    if not m:
        return r, "", ""
    agent, inner = m.group(1), m.group(2)
    if inner.startswith("->"):
        return agent, "instruct", inner[2:].strip()
    return agent, inner, ""


traces, steps = [], []
for folder, sub in SUB.items():
    files = sorted(os.listdir(os.path.join(src, folder)))  # lexicographic order (1, 10, 100, ...) as in the original tables
    for k, f in enumerate(files):
        d = json.load(open(os.path.join(src, folder, f), encoding="utf-8"))
        tid = IDMAP[(folder, f)] if IDMAP else f"{sub}_{k:03d}"
        hist = d["history"]
        ms = int(d["mistake_step"])
        for i, h in enumerate(hist):
            a, act, tgt = parse_role(sub, h)
            steps.append(dict(trace_id=tid, subset=folder, step=i, agent=a, action=act, target_agent=tgt,
                              raw_role=h.get("role", ""), content=h.get("content", ""),
                              is_labelled_mistake_step=int(i == ms)))
        traces.append(dict(trace_id=tid, subset=folder, source_file=f, question_ID=d.get("question_ID"),
                           question=d["question"], ground_truth=d.get("ground_truth"), n_steps=len(hist),
                           mistake_agent=d["mistake_agent"], mistake_step=ms,
                           mistake_step_valid=int(0 <= ms < len(hist)), mistake_reason=d["mistake_reason"]))
T, S = pd.DataFrame(traces), pd.DataFrame(steps)
T = T.assign(_o=T.subset.map({k: i for i, k in enumerate(SUB)})).sort_values(["_o", "trace_id"]).drop(columns="_o").reset_index(drop=True)
S["is_agent_turn"] = ~S.agent.isin(["human", "user", "Computer_terminal"]) & ~S.raw_role.isin(["human"])


def verifier(name):
    return bool(re.search(r"verif|valid", str(name), re.I))


moments, excl = [], []
for t in T.itertuples():
    s = S[S.trace_id == t.trace_id].sort_values("step")
    if not t.mistake_step_valid:
        excl.append(dict(trace_id=t.trace_id, subset=t.subset, reason="invalid mistake step (step not in log)")); continue
    later = s[s.step > t.mistake_step]
    if t.subset == "Hand-Crafted":
        # only the Orchestrator follows the whole conversation
        cand = later[(later.agent == "Orchestrator")] if t.mistake_agent != "Orchestrator" else later.iloc[0:0]
    else:
        # group chat: any other LLM agent; code-execution turns are not LLM turns
        cand = later[(later.agent != t.mistake_agent) & (later.agent != "Computer_terminal")]
    if cand.empty:
        excl.append(dict(trace_id=t.trace_id, subset=t.subset, reason="no other agent who can see the error speaks after it")); continue
    e = cand.iloc[0]
    agent_at = s[s.step == t.mistake_step].agent.iloc[0]
    moments.append(dict(trace_id=t.trace_id, subset=t.subset, mistake_agent=t.mistake_agent,
                        mistake_step=t.mistake_step, exposure_step=int(e.step), exposed_agent=e.agent,
                        exposed_type="orchestrator" if t.subset == "Hand-Crafted" else ("verifier" if verifier(e.agent) else "peer"),
                        steps_since_error=int(e.step - t.mistake_step),
                        relative_error_position=t.mistake_step / t.n_steps,
                        flag_agent_mismatch=int(agent_at != t.mistake_agent),
                        control_prefix_available=int(t.mistake_step >= 1)))
M = pd.DataFrame(moments)
M.insert(0, "moment_id", [f"M{i+1:03d}" for i in range(len(M))])
T.to_csv(os.path.join(out, "ww_traces.csv"), index=False)
S.to_csv(os.path.join(out, "ww_steps.csv"), index=False)
M.to_csv(os.path.join(out, "ww_moments.csv"), index=False)
pd.DataFrame(excl).to_csv(os.path.join(out, "ww_excluded.csv"), index=False)
print(f"{len(T)} traces, {len(S)} steps, {len(M)} moments "
      f"({M.exposed_type.value_counts().to_dict()}), {len(excl)} excluded; "
      f"control prefix available for {M.control_prefix_available.sum()} moments "
      f"({M[M.subset=='Algorithm-Generated'].control_prefix_available.sum()} AG)")
