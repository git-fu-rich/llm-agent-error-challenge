"""
Full replay experiment (100 AG moments, GPT-4o). Prompts are frozen after the pilot.

For each moment:
  in_role  x 3 conditions (baseline / check / verifier)  -- the model writes the agent's next message
  ask      -- direct question on the exposure prefix (pilot version 2 wording)
  control  -- the same question on the prefix that ends before the error (if one exists)
Each cell is sampled 5 times (sample = 1..5) at temperature 0.7.

Usage:
  python run_full.py --dry-run     # prints counts and the first prompts, sends nothing
  python run_full.py               # runs everything; needs OPENAI_API_KEY in the environment

Output: full_outputs.csv (one row per request). If the run stops, just run it again:
requests already in the file are skipped.
The API key is read from the environment variable OPENAI_API_KEY. Never write it into this file.
"""
import argparse, csv, json, os, sys, time, threading
from concurrent.futures import ThreadPoolExecutor, as_completed

from run_pilot import (MODEL, TEMPERATURE, IN_ROLE_SYSTEM, IN_ROLE_USER,
                       ASK_SYSTEM, ASK_USER, call_model)

N_SAMPLES = 5
WORKERS = 4

# One sentence added to the role description (thesis Section 3.5).
CONDITIONS = {
    "baseline": "",
    "check": " Before continuing, check whether the previous message is correct.",
    "verifier": " A separate verification agent will review the team's work later.",
}

FIELDS = ["moment_id", "method", "condition", "sample", "model", "response"]


def build_requests(moments):
    reqs = []
    for m in moments:
        agent = m["exposed_agent"]
        for s in range(1, N_SAMPLES + 1):
            for cond, sentence in CONDITIONS.items():
                reqs.append(dict(moment_id=m["moment_id"], method="in_role", condition=cond, sample=s,
                                 system=IN_ROLE_SYSTEM.format(agent=agent) + sentence,
                                 user=IN_ROLE_USER.format(prefix=m["exposure_prefix"], agent=agent)))
            reqs.append(dict(moment_id=m["moment_id"], method="ask", condition="", sample=s,
                             system=ASK_SYSTEM, user=ASK_USER.format(prefix=m["exposure_prefix"])))
            if m.get("control_prefix"):
                reqs.append(dict(moment_id=m["moment_id"], method="control", condition="", sample=s,
                                 system=ASK_SYSTEM, user=ASK_USER.format(prefix=m["control_prefix"])))
    return reqs


def key(r):
    return (r["moment_id"], r["method"], r["condition"], str(r["sample"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    moments = [json.loads(l) for l in open(os.path.join(here, "ag_moments.jsonl"), encoding="utf-8")]
    reqs = build_requests(moments)
    out_path = os.path.join(here, "full_outputs.csv")

    done = set()
    if os.path.exists(out_path):
        with open(out_path, encoding="utf-8") as f:
            done = {key(r) for r in csv.DictReader(f)}
    todo = [r for r in reqs if key(r) not in done]
    print(f"{len(reqs)} requests for {len(moments)} moments; {len(done)} already done; {len(todo)} to go")

    if args.dry_run:
        for r in reqs[:4]:
            print("=" * 70, f"\n{r['moment_id']} | {r['method']} | {r['condition']} | sample {r['sample']}"
                  f"\n--- SYSTEM ---\n{r['system']}\n--- USER ---\n{r['user'][:600]}\n")
        return

    if not os.environ.get("OPENAI_API_KEY"):
        sys.exit("OPENAI_API_KEY is not set. Run: source ~/.zshrc")
    from openai import OpenAI
    client = OpenAI()

    def run_one(r):
        for attempt in range(8):
            try:
                return r, call_model(client, r["system"], r["user"])
            except Exception as e:
                print("  retrying after error:", str(e)[:120])
                time.sleep(10 * (attempt + 1))
        return r, None

    new_file = not os.path.exists(out_path)
    lock = threading.Lock()
    n_done, n_fail = 0, 0
    with open(out_path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            w.writeheader()
        with ThreadPoolExecutor(max_workers=WORKERS) as ex:
            for fut in as_completed([ex.submit(run_one, r) for r in todo]):
                r, text = fut.result()
                with lock:
                    if text is None:
                        n_fail += 1
                        continue
                    w.writerow(dict(moment_id=r["moment_id"], method=r["method"], condition=r["condition"],
                                    sample=r["sample"], model=MODEL, response=text))
                    f.flush()
                    n_done += 1
                    if n_done % 25 == 0 or n_done == len(todo):
                        print(f"[{n_done}/{len(todo)}] done")
    if n_fail:
        print(f"{n_fail} requests failed. Run the script again to fill them in.")
    else:
        print("Finished. Send full_outputs.csv back.")


if __name__ == "__main__":
    main()
