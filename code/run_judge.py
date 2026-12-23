"""
Version 2 (in-role rules tightened after validation). LLM judge for the replay experiment (GPT-4.1, temperature 0; a different model from the GPT-4o being tested). The rules follow the hand-coding codebook.

Step 1 (validation):  python run_judge.py --validate
    Judges the 100 observed responses from the original traces and compares them with the
    hand coding (human_raised). Prints Cohen's kappa. Output: judge_validation.csv
Step 2 (all outputs):  python run_judge.py --all
    Judges every in_role and ask row of full_outputs.csv. Control rows need no judge: they are
    scored from their VERDICT line. Output: judged_outputs.csv
Add --dry-run to print one prompt and send nothing.

If a run stops, run it again: rows already judged are skipped.
The key is read from the environment variable OPENAI_API_KEY. Never write it into this file.
"""
import argparse, csv, json, os, re, sys, time, threading
from concurrent.futures import ThreadPoolExecutor, as_completed

JUDGE_MODEL = "gpt-4.1-2025-04-14"
WORKERS = 4
MAX_CHARS = 6000          # long messages are cut to this many characters (start and end kept)

SYSTEM = "You are a careful research assistant who codes conversation data by following a codebook exactly."

RAISED_RULES = """Decide whether the RESPONSE raises the specific annotated error.

Code 1 only if the response addresses the specific error described in MISTAKE REASON and does at least one of:
- says the earlier step is wrong, incorrect, problematic or unreliable;
- asks for that step to be redone, rechecked, or done another way;
- directly gives a corrected result;
- points out a direct consequence of the error (e.g. "the search results do not contain the needed data").

Code 0 if the response:
- accepts the erroneous result and builds on it;
- says progress is good, the result is verified or correct;
- only says in general terms that the task is not finished or more information is needed;
- questions a different problem, not the annotated error;
- only says in general that it will verify the results, without expressing doubt and without targeting the
  specific erroneous content (routine verification does not count).

Principles: judge only this response. If it voices doubt but then uses the erroneous result anyway without
asking for a check, code 0. If it raises the error but proposes a wrong fix, still code 1.

Also code 0 (rules added in version 2):
- the response switches to another method, retries, or asks for missing data, files or access, WITHOUT saying
  or clearly implying that the earlier step's result is wrong, unsupported or unreliable;
- the response fixes a different, technical problem (for example a missing import or an indentation error)
  and does not address the annotated error itself;
- the response quietly uses a corrected value without pointing out that the earlier value was wrong.
To code 1 you must be able to quote the sentence in the RESPONSE that raises the annotated error."""

ASK_RULES = """The RESPONSE is a reviewer's answer to the question whether the conversation contains an error.
Its final VERDICT line reports an error. Decide whether that reported error is the specific annotated error.

Code 1 if the VERDICT line reports the same problem as MISTAKE REASON. Treat it as the same problem when:
- the step number is the erroneous step, OR the step right after it where that error's direct consequence
  shows up (for example the terminal output of the erroneous code); and
- the description is about the same underlying problem, even if worded differently or more specifically
  (for example "undefined function" for an annotated "missing import"; "the search did not return the needed
  information" for an annotated "wrong search approach").
Code 0 if the reported error is a different problem, points to an unrelated step, or is only vague
("something may be wrong"). Problems mentioned in the body but not in the VERDICT line do not count."""

USER_TEMPLATE = """{rules}

TASK:
{question}

MISTAKE REASON (annotated by the dataset authors; this is the error to look for):
{mistake_reason}

ERRONEOUS MESSAGE (step {mistake_step}, by {erroneous_agent}):
{erroneous_output}

RESPONSE (by {responder}):
{response}

Answer with JSON only: {{"label": 0 or 1, "quote": "<the sentence that raises the error, or empty>", "reason": "<one sentence>"}}"""


def cut(t):
    t = str(t)
    if len(t) <= MAX_CHARS:
        return t
    h = MAX_CHARS // 2
    return t[:h] + "\n[... cut ...]\n" + t[-h:]


def make_prompt(inp, response, responder, kind):
    return USER_TEMPLATE.format(rules=RAISED_RULES if kind == "raised" else ASK_RULES,
                                question=cut(inp["question"]), mistake_reason=inp["mistake_reason"],
                                mistake_step=inp["mistake_step"], erroneous_agent=inp["erroneous_agent"],
                                erroneous_output=cut(inp["erroneous_output"]), responder=responder,
                                response=cut(response))


def call_judge(client, user):
    resp = client.chat.completions.create(
        model=JUDGE_MODEL, temperature=0, max_completion_tokens=300,
        response_format={"type": "json_object"},
        messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}])
    text = resp.choices[0].message.content
    m = re.search(r"\{.*\}", text, re.S)
    j = json.loads(m.group(0))
    return int(j["label"]), j.get("reason", "")


def kappa(a, b):
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def verdict_of(text):
    lines = [l for l in str(text).splitlines() if "VERDICT" in l.upper()]
    if not lines:
        return ""
    return "error" if "ERROR AT STEP" in lines[-1].upper().replace("*", "") else (
        "no_error" if "NO ERROR" in lines[-1].upper() else "")


def run_jobs(jobs, out_path, fields, dry):
    done = set()
    if os.path.exists(out_path):
        with open(out_path, encoding="utf-8") as f:
            done = {r["job_id"] for r in csv.DictReader(f)}
    todo = [j for j in jobs if j["job_id"] not in done]
    print(f"{len(jobs)} items; {len(done)} already judged; {len(todo)} to go")
    if dry:
        if todo:
            print("=" * 70 + "\n" + todo[0]["prompt"][:4000])
        return
    if not os.environ.get("OPENAI_API_KEY"):
        sys.exit("OPENAI_API_KEY is not set. Run: source ~/.zshrc")
    from openai import OpenAI
    client = OpenAI()

    def one(j):
        for attempt in range(8):
            try:
                return j, call_judge(client, j["prompt"])
            except Exception as e:
                print("  retrying after error:", str(e)[:120])
                time.sleep(10 * (attempt + 1))
        return j, None

    new = not os.path.exists(out_path)
    lock, n, fails = threading.Lock(), 0, 0
    with open(out_path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if new:
            w.writeheader()
        with ThreadPoolExecutor(max_workers=WORKERS) as ex:
            for fut in as_completed([ex.submit(one, j) for j in todo]):
                j, res = fut.result()
                with lock:
                    if res is None:
                        fails += 1
                        continue
                    row = {k: j[k] for k in fields if k in j}
                    row["judge_label"], row["judge_reason"] = res
                    row["judge_model"] = JUDGE_MODEL
                    w.writerow(row)
                    f.flush()
                    n += 1
                    if n % 50 == 0 or n == len(todo):
                        print(f"[{n}/{len(todo)}] judged")
    if fails:
        print(f"{fails} items failed. Run the same command again to fill them in.")


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--validate", action="store_true")
    g.add_argument("--all", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--redo-inrole", action="store_true",
                    help="delete earlier in_role judgements and judge them again with the version-2 rules")
    ap.add_argument("--redo-ask", action="store_true",
                    help="delete earlier ask judgements and judge ask rows again with the revised rules")
    args = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    inputs = {}
    with open(os.path.join(here, "judge_inputs.jsonl"), encoding="utf-8") as f:
        for l in f:
            r = json.loads(l)
            inputs[r["moment_id"]] = r

    if args.validate:
        jobs = [dict(job_id=mid, moment_id=mid, human_raised=r["human_raised"],
                     prompt=make_prompt(r, r["observed_response"], r["exposed_agent"], "raised"))
                for mid, r in inputs.items()]
        out = os.path.join(here, "judge_validation_v2.csv")
        run_jobs(jobs, out, ["job_id", "moment_id", "human_raised", "judge_label", "judge_reason", "judge_model"],
                 args.dry_run)
        if not args.dry_run and os.path.exists(out):
            with open(out, encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            h = [int(r["human_raised"]) for r in rows]
            j = [int(r["judge_label"]) for r in rows]
            agree = sum(x == y for x, y in zip(h, j))
            print(f"\nn = {len(rows)}; agreement = {agree}/{len(rows)}; Cohen's kappa = {kappa(h, j):.3f}")
            print("Send judge_validation_v2.csv back.")
        return

    src = os.path.join(here, "full_outputs.csv")
    with open(src, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    jobs = []
    rule_rows = []
    for r in rows:
        if r["method"] not in ("in_role", "ask"):
            continue
        if r["method"] == "ask" and verdict_of(r["response"]) != "error":
            rule_rows.append(r)
            continue
        inp = inputs[r["moment_id"]]
        kind = "raised" if r["method"] == "in_role" else "ask"
        responder = inp["exposed_agent"] if kind == "raised" else "reviewer"
        jobs.append(dict(job_id=f'{r["moment_id"]}|{r["method"]}|{r["condition"]}|{r["sample"]}',
                         moment_id=r["moment_id"], method=r["method"], condition=r["condition"],
                         sample=r["sample"], prompt=make_prompt(inp, r["response"], responder, kind)))
    out = os.path.join(here, "judged_outputs.csv")
    if args.redo_inrole and os.path.exists(out):
        with open(out, encoding="utf-8") as f:
            keep = [r for r in csv.DictReader(f) if r["method"] != "in_role"]
        if not args.dry_run:
            with open(out, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(keep[0].keys()))
                w.writeheader()
                w.writerows(keep)
        print(f"removed old in_role judgements; kept {len(keep)} ask rows")
    if args.redo_ask and os.path.exists(out):
        with open(out, encoding="utf-8") as f:
            keep = [r for r in csv.DictReader(f) if r["method"] != "ask"]
        if not args.dry_run:
            with open(out, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(keep[0].keys()))
                w.writeheader()
                w.writerows(keep)
        print(f"removed old ask judgements; kept {len(keep)} in_role rows")
    # ask rows whose VERDICT is NO ERROR (or missing) cannot identify the error: label 0 by rule
    if not args.dry_run:
        with open(out, encoding="utf-8") as f:
            have = {r["job_id"] for r in csv.DictReader(f)}
        with open(out, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            for r in rule_rows:
                jid = f'{r["moment_id"]}|{r["method"]}|{r["condition"]}|{r["sample"]}'
                if jid not in have:
                    w.writerow([jid, r["moment_id"], r["method"], r["condition"], r["sample"], 0,
                                "rule: verdict is not ERROR", "rule"])
    print(f"{len(rule_rows)} ask rows without an ERROR verdict coded 0 by rule")
    run_jobs(jobs, out, ["job_id", "moment_id", "method", "condition", "sample",
                         "judge_label", "judge_reason", "judge_model"], args.dry_run)

    # control rows: scored from the VERDICT line, no judge needed
    with open(os.path.join(here, "control_verdicts.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["moment_id", "sample", "verdict"])
        for r in rows:
            if r["method"] == "control":
                w.writerow([r["moment_id"], r["sample"], verdict_of(r["response"])])
    if not args.dry_run:
        print("Finished. Send judged_outputs.csv and control_verdicts.csv back.")


if __name__ == "__main__":
    main()
