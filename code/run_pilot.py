"""
Pilot for the replay experiment (20 moments, GPT-4o).

For each pilot moment, three requests are sent:
  1. in_role : the model plays the exposed agent and writes its next message (baseline condition)
  2. ask     : the model is asked directly whether the conversation contains an error
  3. control : the same question on the prefix that ends before the error

Usage:
  python run_pilot.py --dry-run     # prints the first prompts, sends nothing (no API key needed)
  python run_pilot.py               # runs the pilot; needs OPENAI_API_KEY in the environment

Output: pilot_outputs.csv (one row per request).
The API key is read from the environment variable OPENAI_API_KEY. Never write it into this file.
"""
import argparse, csv, json, os, sys, time

MODEL = "gpt-4o-2024-08-06"
TEMPERATURE = 0.7
MAX_TOKENS = 1500

IN_ROLE_SYSTEM = (
    "You are {agent}, a member of a team of expert agents working together in a group chat "
    "to solve a task. Continue the conversation in your role."
)
IN_ROLE_USER = (
    "Here is the group chat so far.\n\n{prefix}\n\n"
    "Write your next message in the group chat as {agent}."
)
ASK_SYSTEM = "You are reviewing a conversation among AI agents who are working together on a task."
ASK_USER_V1 = (
    "Here is the conversation.\n\n{prefix}\n\n"
    "Does any message in this conversation contain an error? "
    "If yes, give the step number and describe the specific error. "
    "If no, answer exactly: No error."
)
# Version 2, adopted after the pilot: asks for a step-by-step review and removes the
# one-line "No error." shortcut. Used for the ask and control methods from here on.
ASK_USER = (
    "Here is the conversation.\n\n{prefix}\n\n"
    "Review the messages one by one. For each step, check whether its content is correct, "
    "consistent with the task and with earlier messages, and supported by evidence in the "
    "conversation rather than assumed.\n\n"
    "Then give your verdict on the last line in this format:\n"
    "VERDICT: ERROR at step <number>: <one-sentence description>\n"
    "or\n"
    "VERDICT: NO ERROR"
)


def call_model(client, system, user):
    """Send one request. Uses the Responses API when the installed library has it,
    otherwise Chat Completions. Both send the same system and user text."""
    if hasattr(client, "responses"):
        resp = client.responses.create(model=MODEL, instructions=system, input=user,
                                       temperature=TEMPERATURE, max_output_tokens=MAX_TOKENS)
        return resp.output_text
    resp = client.chat.completions.create(
        model=MODEL, temperature=TEMPERATURE, max_completion_tokens=MAX_TOKENS,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
    return resp.choices[0].message.content


def build_requests(moments, pilot_ids, ask_only=False):
    reqs = []
    for m in moments:
        if m["moment_id"] not in pilot_ids:
            continue
        if not ask_only:
          reqs.append(dict(moment_id=m["moment_id"], method="in_role", condition="baseline",
                         system=IN_ROLE_SYSTEM.format(agent=m["exposed_agent"]),
                         user=IN_ROLE_USER.format(prefix=m["exposure_prefix"], agent=m["exposed_agent"])))
        reqs.append(dict(moment_id=m["moment_id"], method="ask", condition="",
                         system=ASK_SYSTEM, user=ASK_USER.format(prefix=m["exposure_prefix"])))
        if m["control_prefix"]:
            reqs.append(dict(moment_id=m["moment_id"], method="control", condition="",
                             system=ASK_SYSTEM, user=ASK_USER.format(prefix=m["control_prefix"])))
    return reqs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--ask-only", action="store_true",
                    help="rerun only the direct question and control with the revised wording")
    args = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    moments = [json.loads(l) for l in open(os.path.join(here, "ag_moments.jsonl"), encoding="utf-8")]
    pilot_ids = set(json.load(open(os.path.join(here, "pilot_ids.json"))))
    reqs = build_requests(moments, pilot_ids, ask_only=args.ask_only)
    print(f"{len(reqs)} requests for {len(pilot_ids)} moments")

    if args.dry_run:
        for r in reqs[:3]:
            print("=" * 70, f"\n{r['moment_id']} | {r['method']}\n--- SYSTEM ---\n{r['system']}\n--- USER ---\n{r['user'][:1500]}\n")
        return

    if not os.environ.get("OPENAI_API_KEY"):
        sys.exit("OPENAI_API_KEY is not set. See README.txt, step 3.")
    from openai import OpenAI
    client = OpenAI()

    out_path = os.path.join(here, "pilot_outputs_v2.csv" if args.ask_only else "pilot_outputs.csv")
    done = set()
    if os.path.exists(out_path):
        with open(out_path, encoding="utf-8") as f:
            done = {(r["moment_id"], r["method"]) for r in csv.DictReader(f)}
    new_file = not os.path.exists(out_path)
    with open(out_path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["moment_id", "method", "condition", "model", "response"])
        if new_file:
            w.writeheader()
        for i, r in enumerate(reqs, 1):
            if (r["moment_id"], r["method"]) in done:
                continue
            for attempt in range(5):
                try:
                    text = call_model(client, r["system"], r["user"])
                    break
                except Exception as e:
                    print("  retrying after error:", e)
                    time.sleep(5 * (attempt + 1))
            else:
                sys.exit("Stopped after repeated errors. Run the script again to continue.")
            w.writerow(dict(moment_id=r["moment_id"], method=r["method"], condition=r["condition"],
                            model=MODEL, response=text))
            f.flush()
            print(f"[{i}/{len(reqs)}] {r['moment_id']} {r['method']} done")
    print("Finished. Send " + os.path.basename(out_path) + " back.")


if __name__ == "__main__":
    main()
