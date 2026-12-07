# Validation

## End-to-end checks on 2026-12-08

The three packages installed together in a new Linux Python 3.11 virtual
environment based on upstream commit `d46b8a0`. The run used the bundled
configuration, previously downloaded model weights, a local Ollama service
and CPU embeddings. Both runs generated new delivery manifests, databases and
answers. The second run also generated a new CARLA recording.

- **Bundled Town04 example.** The 400-satellite backhaul and FIFO replay
  delivered all ten frames by the 30-second deadline. All ten captions matched
  the delivered image hashes. The QA command reopened the database and answered
  a separate question before evaluation. All 22 evaluation questions completed.
  This run scored 15/22 (68.18%), with 6/10 presence, 7/10 camera location
  and 2/2 UAV attribution answers correct.
- **New CARLA recording.** CARLA 0.9.16 recorded two UAVs in Town04 for two
  seconds at 2 FPS. All eight RGB frames reached the receiver. With
  `--interval 3`, the database contained the first observation for each UAV.
  A query restricted to UAV 1 returned its initial camera coordinates within
  0.001 m of the recorder pose. The question used a reference from this capture.
- **Regression tests.** All 46 recorder, NTN and QA tests passed. LangGraph
  and Milvus Lite emitted deprecation warnings. `pip check` passed.

To repeat the bundled run, follow the [Town04 instructions](README.md#run-the-town04-workflow).
The accuracy depends on model output. These checks cover the released RGB,
delivery and QA pipeline. Paper optimization experiments require additional
implementations described in the [release scope](README.md#code).

## Sample inference — 2026-10-03

Real local inference used Qwen3-VL-8B, Mxbai-Embed-Large-v1 on CPU, and Qwen3-8B
with Python 3.11. All ten Town04 example images produced captions and persisted
memories; the Milvus database was reopened and verified to contain ten rows.
All 22 questions completed, and a separate UAV 1 query retrieved only UAV 1 memories.

| Question type | Correct / total |
| --- | ---: |
| Presence | 6 / 10 |
| Where, observing camera XY distance ≤ 50 m | 7 / 10 |
| Which-UAV, exact ID set | 1 / 2 |
| Total | 14 / 22 (63.64%) |

The sample checks the QA workflow and interfaces. It uses camera-coordinate
references and does not reproduce the paper experiments. CARLA collection,
NTN delivery, fresh installation, and multi-machine deployment were not rerun.

### October regression and packaging checks

- QA: 18 tests passed, including bounded parsing/retry and UAV-filtering checks.
- NTN: 12 tests passed.
- Following the upstream documentation merge, recorder and NTN wheels built;
  wheel-only imports, CLI help, package metadata, and documentation links passed.

The inference run is `runs/verify_20261003_142031/`. Its report, commands, model
and source hashes, answer traces, and logs remain local; generated runs are ignored
by Git. Source maintenance records are in
[provenance.json](multi_agent_question_answering/provenance.json).
[Earlier validation records](https://github.com/KevinLADLee/OpenMAMS/blob/2473913228f3805739b069ab61767e23faf345c2/VALIDATION.md)
remain in Git history.
