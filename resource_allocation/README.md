# PMAS resource allocation

Replay 20 three-UAV trials on CPU. MemCen selects uploads and allocates
transmit power to maximize Quality of Memory (QoM). QA scores come from
[precomputed measurements](../dataset/pmas/qa/qa_table.json), so the benchmark
runs without a model server or raw video.

## Quick start

From the repository root on Linux with Python 3.11, run the following commands.

```bash
python3.11 -m venv resource_allocation/.venv
resource_allocation/.venv/bin/python -m pip install -r resource_allocation/requirements.txt
bash resource_allocation/run_pmas.sh
```

MemCen uses penalty successive optimization (PSO) by default.
SenCen maximizes upload count, ComCen maximizes sum spectral efficiency,
and FairCen maximizes minimum spectral efficiency. Remember keeps the
initial memory without requesting uploads.

Use enumeration to reproduce Table VII and check the QoM gap.

```bash
bash resource_allocation/run_pmas.sh enumeration
```

Use `--help` for options or `--output PATH` to choose a new output directory.

## Data and evaluation

| File | Contents |
| --- | --- |
| [captions.jsonl](../dataset/pmas/captions/captions.jsonl) | 40 COLMAP positions per UAV, paired by rank in each flight's sequence. |
| [payloads.json](../dataset/pmas/resource_allocation/payloads.json) | Measured JPEG counts and sizes, traffic multiplier, initial UAV schedule, channel seeds and power limits. |
| [gae_scores.json](../dataset/pmas/gae/gae_scores.json) | GAE accuracy and QoM matrices. Rows index initial UAVs and columns index candidates. |
| [qa_table.json](../dataset/pmas/qa/qa_table.json) | Qwen3-30B Top-5 retrieval results for 20 questions and all eight UAV subsets. |

Each trial uses the same initial UAV and channel realization across methods.
The server combines its initial memory with completed uploads, then looks up
the QA score. To run live retrieval, see [Evaluate PMAS](../README.md#evaluate-pmas).

## Results

Each run writes to a new directory under `resource_allocation/runs/`.

- `trials.csv` records selections, power, rates, QoM and QA per trial.
  `qa_rag_accuracy` measures QA accuracy and `qa_oracle_accuracy` measures evidence coverage.
  Table VII uses `raw_sum_rate_bps`. Use `final_sum_rate_bps` for completed uploads.
- `summary_by_method.csv` reports method averages and QA standard deviations.
- `manifest.json` records input hashes, settings and solver versions.
- `median_gap.csv` reports `enum_qom - pso_qom` and the gap relative to `enum_qom`.
  Enumeration reruns PSO on the same median channel for this comparison.
  Default PSO averages rates over ten channel samples. A blank gap indicates
  an infeasible PSO subset. The relative gap is also blank for a zero optimum.
