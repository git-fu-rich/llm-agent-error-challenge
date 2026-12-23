# Do LLM agents challenge each other's errors?

Code, data and outputs for the master's thesis *Do LLM agents challenge each other's errors? First responses to decisive errors in multi-agent task execution* (Chenyiwei Fu, Columbia University, QMSS, 2026).

The thesis has three parts:

- **RQ1** – unchallenged errors across frameworks in MAST-Data (logistic regression on a matched sample of 780 traces).
- **RQ2/RQ3** – first responses to decisive errors in Who&When (132 first-exposure moments), and a replay experiment with GPT-4o that varies how the responder is asked (direct question vs in-role), its role (verifier vs peer), a check instruction, and a later-verifier notice. Replies are scored by a GPT-4.1 judge validated against human coding.
- **Probe** – a linear probe on Qwen2.5-3B-Instruct hidden states that tests whether a decisive error is linearly readable from the conversation prefix.

## Folder structure

```
code/      analysis scripts (MIT licence)
data/      inputs derived from MAST-Data and Who&When
outputs/   model outputs, judge labels, human coding and result files reported in the thesis
```

### code/

| Script | What it does | Thesis section |
|---|---|---|
| `rq1_clean.py` | Cleans the MAST trace table (`data/mast_full_traces.csv`) into `mast_rq1_clean.csv` | 3.2, 5.1 |
| `export_mast_labels.py` | Exports the MAST failure-mode labels (`python export_mast_labels.py ../data/MAD_full_dataset.json`) | 3.2 |
| `rq1_revision.py` | Benchmark labels, matched sample, main logistic model, cell-specific and per-mode results | 5.1 |
| `rq1_round2.py` | Task-clustered Wald test, task-level bootstrap, OpenManus label versions, OpenManus audit | 5.1 |
| `01_build_whowhen_tables.py` | Builds trace, step and moment tables and the 132 first-exposure moments from Who&When | 3.3, 4 |
| `run_pilot.py` | Pilot replay with GPT-4o (`gpt-4o-2024-08-06`) | 3.4 |
| `run_full.py` | Full replay and control prefixes | 3.4, 5.3 |
| `run_judge_v1.py` | First (broad) judge, kept for comparison | 3.7 |
| `run_judge.py` | Final judge (`gpt-4.1-2025-04-14`): `--validate` on the 40-case validation set, `--all` on all outputs | 3.7, 5.3 |
| `replay_analysis.py` | GEE models A and B, Holm correction, power | 5.3 |
| `probe_extract.py` | Extracts Qwen2.5-3B-Instruct hidden states for 400 prefixes (writes `probe_states.npz`, not included, ~GB) | 3.5 |
| `probe_train.py` | Nested cross-validated linear probe | 5.3 |
| `probe_followup.py` | Text-only baseline and comparison | 5.3 |

The prompts used for the replay and the judge are written out in `run_pilot.py`, `run_full.py` and `run_judge.py`.

### data/

| File | Contents |
|---|---|
| `mast_full_traces.csv` | One row per MAST-Data trace with framework, model, benchmark and the 14 failure-mode labels |
| `mast_rq1_clean.csv` | Cleaned RQ1 table (output of `rq1_clean.py`) |
| `mast_rq1_revision_data.csv` | Analysis table with benchmark key, task id and outcome (output of `rq1_revision.py`) |
| `openmanus_audit.csv` | Trace-level audit of the 30 OpenManus traces (output of `rq1_round2.py`) |
| `ww_traces.csv`, `ww_steps.csv` | Who&When trace and step tables (184 traces, 4,092 steps) |
| `whowhen_trace_id_map.csv` | Maps each trace ID used in the thesis (`HC_000` … `AG_125`) to its Who&When source file |
| `ww_moments_coded.xlsx` | The 132 first-exposure moments with the author's coding (raised, detectable) and the 52 excluded traces |
| `ag_moments.jsonl` | The 100 Algorithm-Generated moments used in the replay, with the conversation prefix |
| `pilot_ids.json` | Moment IDs used in the pilot |
| `probe_inputs.jsonl` | The 400 prefixes used for the probe |

### outputs/

| File | Contents |
|---|---|
| `pilot_outputs.csv`, `full_outputs.csv` | GPT-4o replay replies |
| `control_verdicts.csv` | Replies to the 400 control prefixes (396 with a verdict) |
| `judge_inputs.jsonl` | Inputs sent to the judge |
| `judged_outputs_v1.csv`, `judged_outputs_v2.csv` | Judge labels from the first and final judge (v2 is used in the thesis) |
| `validation_40_round3_1.xlsx`, `judge_validation_v2.csv` | Human labels on the 40-case validation set and judge agreement |
| `independent_coding_40_response.xlsx` | Independent human coding of 40 fresh moments (coder anonymised) |
| `independent_coding_40_merged.csv` | The same 40 moments merged with the author's codes, used for Cohen's kappa |
| `rq1_revision_results.txt`, `rq1_round2_sensitivity.csv` | RQ1 results |
| `replay_v2.txt` | Replay GEE results |
| `probe_results.csv`, `probe_summary.txt`, `probe_followup.txt` | Probe results. `probe_train.py` also runs a permutation test that shuffles labels within each cut point; its p-value appears in `probe_summary.txt` but is not reported in the thesis, because that shuffle does not preserve the dependence among prefixes of the same trace. |

## How to reproduce

```bash
pip install -r requirements.txt
```

**RQ1.** Download `MAD_full_dataset.json` from the Hugging Face dataset [`mcemri/MAD`](https://huggingface.co/datasets/mcemri/MAD) (SHA-256 `d636ac63dfc1c6af2d312e862f4b7d383b62d3898d431ccd0e7a79d21d85406f`) and put it in `data/`. Then:

```bash
cd code
python rq1_clean.py
python rq1_revision.py
python rq1_round2.py
```

**Who&When moments.** Clone [`mingyin1/Agents_Failure_Attribution`](https://github.com/mingyin1/Agents_Failure_Attribution) and check out commit `d14db54` (21 June 2025). A later update to that repository (9 July 2025) changed the labelled mistake step of three Hand-Crafted traces, so later commits give slightly different moments.

```bash
git clone https://github.com/mingyin1/Agents_Failure_Attribution
cd Agents_Failure_Attribution && git checkout d14db54 && cd -
python code/01_build_whowhen_tables.py "Agents_Failure_Attribution/Who&When" rebuilt data/whowhen_trace_id_map.csv
```

This reproduces the 132 moments (57 peer, 43 verifier, 32 orchestrator), the 52 exclusions and the 112 control prefixes with the same IDs as in `data/`.

**Replay, judge and probe.** These scripts read their inputs from their own folder, so copy the inputs next to them first:

```bash
cd code
cp ../data/ag_moments.jsonl ../data/pilot_ids.json ../data/probe_inputs.jsonl .
```

The replay and judge scripts call the OpenAI API and read the key from the environment variable `OPENAI_API_KEY` (never from a file). Each script has a `--dry-run` option that builds the requests without calling the API.

```bash
export OPENAI_API_KEY=...        # your own key
python run_full.py
python run_judge.py --validate
python run_judge.py --all
python replay_analysis.py ../outputs/judged_outputs_v2.csv
```

The probe needs the Hugging Face model `Qwen/Qwen2.5-3B-Instruct` (about 6 GB; runs on an Apple M-series laptop):

```bash
python probe_extract.py
python probe_train.py
python probe_followup.py
```

API replies are not fully deterministic, so a new run of the replay or judge will differ slightly from the files in `outputs/`. The statistics in the thesis are computed from the files in `outputs/`.

## Data sources and licences

- **MAST-Data** (Cemri et al., *Why Do Multi-Agent LLM Systems Fail?*), Hugging Face `mcemri/MAD`, licence **CC BY 4.0**. `data/mast_full_traces.csv`, `mast_rq1_clean.csv` and `mast_rq1_revision_data.csv` are derived from it and are shared under the same licence, with attribution to the original authors.
- **Who&When** (Zhang et al., *Which Agent Causes Task Failures and When?*), GitHub `mingyin1/Agents_Failure_Attribution`, commit `d14db54`, licence **MIT**. `ww_*` files, `ag_moments.jsonl` and `probe_inputs.jsonl` are derived from it.
- Model outputs in `outputs/` were generated with OpenAI GPT-4o and GPT-4.1 through the OpenAI API.
- Code in `code/`: MIT licence (see `LICENSE`).

## Citation

Fu, C. (2026). *Do LLM agents challenge each other's errors? First responses to decisive errors in multi-agent task execution* (Master's thesis). Columbia University.
