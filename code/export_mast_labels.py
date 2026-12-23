"""Run this on your own computer if MAD_full_dataset.json is too big to upload.

Usage:
    python export_mast_labels.py MAD_full_dataset.json

It writes mast_labels.csv (a few hundred KB): one row per trace with the
framework, model, benchmark, trace id and the 14 MAST labels. The traces
themselves are left out. Upload mast_labels.csv instead of the JSON.
"""
import csv
import json
import sys

FMS = ["1.1", "1.2", "1.3", "1.4", "1.5", "2.1", "2.2", "2.3", "2.4", "2.5", "2.6", "3.1", "3.2", "3.3"]

src = sys.argv[1] if len(sys.argv) > 1 else "MAD_full_dataset.json"
with open(src, encoding="utf-8") as f:
    data = json.load(f)

with open("mast_labels.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["row", "mas_name", "llm_name", "benchmark_name", "trace_id"] + ["fm_" + k for k in FMS])
    for i, r in enumerate(data):
        ann = r.get("mast_annotation") or {}
        w.writerow([i, r.get("mas_name"), r.get("llm_name"), r.get("benchmark_name"), r.get("trace_id")]
                   + [ann.get(k, "") for k in FMS])

print(f"Wrote mast_labels.csv with {len(data)} rows.")
