"""
Linear probe, step 1: extract hidden states from Qwen2.5 on your Mac.

For each of the 400 conversation prefixes in probe_inputs.jsonl (100 AG traces, cut after step 1, 2, 3, 4),
the model reads the prefix once and we save the hidden state of the LAST token at every layer.
No text is generated. Nothing is sent to any API.

Usage:
  python probe_extract.py --dry-run     # shows which model will be used and the first prefix
  python probe_extract.py               # runs (first run downloads the model from Hugging Face)

Model: Qwen2.5-7B-Instruct if the Mac has 32 GB memory or more, otherwise Qwen2.5-3B-Instruct.
Output: probe_states.npz  (if the run stops, run it again: finished prefixes are kept in probe_states_partial/)
"""
import argparse, json, os, subprocess, sys, time
import numpy as np

MAX_TOKENS = 4096   # longer prefixes keep their LAST 4096 tokens (the end, where the latest steps are)


def mac_memory_gb():
    try:
        return int(subprocess.check_output(["sysctl", "-n", "hw.memsize"]).strip()) / 2**30
    except Exception:
        return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--model", default=None, help="override, e.g. Qwen/Qwen2.5-3B-Instruct")
    args = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    rows = [json.loads(l) for l in open(os.path.join(here, "probe_inputs.jsonl"), encoding="utf-8")]
    mem = mac_memory_gb()
    model_name = args.model or ("Qwen/Qwen2.5-7B-Instruct" if mem >= 30 else "Qwen/Qwen2.5-3B-Instruct")
    print(f"memory {mem:.0f} GB -> model {model_name}; {len(rows)} prefixes")
    if args.dry_run:
        print("=" * 60 + "\n" + rows[0]["text"][:1200])
        return

    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print("device:", device)
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float16).to(device)
    model.eval()

    part_dir = os.path.join(here, "probe_states_partial")
    os.makedirs(part_dir, exist_ok=True)
    t0 = time.time()
    for i, r in enumerate(rows, 1):
        path = os.path.join(part_dir, r["id"] + ".npy")
        if os.path.exists(path):
            continue
        ids = tok(r["text"], return_tensors="pt").input_ids[:, -MAX_TOKENS:].to(device)
        with torch.no_grad():
            out = model(ids, output_hidden_states=True)
        # hidden_states: tuple of (layers+1) tensors [1, seq, dim]; take last token of each layer
        h = torch.stack([hs[0, -1, :] for hs in out.hidden_states]).float().cpu().numpy()
        np.save(path, h.astype(np.float32))
        if device == "mps":
            torch.mps.empty_cache()
        if i % 10 == 0 or i == len(rows):
            el = time.time() - t0
            print(f"[{i}/{len(rows)}] {el/60:.1f} min elapsed")

    X = np.stack([np.load(os.path.join(part_dir, r["id"] + ".npy")) for r in rows])   # [n, layers+1, dim]
    np.savez_compressed(os.path.join(here, "probe_states.npz"), X=X,
                        ids=np.array([r["id"] for r in rows]), model=model_name)
    print(f"Saved probe_states.npz  shape={X.shape}. Next: python probe_train.py")


if __name__ == "__main__":
    main()
