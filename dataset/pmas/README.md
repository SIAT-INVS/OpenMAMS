# PMAS

The Panoramic Multi-Agent System (PMAS) dataset contains real-world observations from three UAVs.

## Map

[Animated 3D map](../../README.md#pmas-map) · [Point cloud](colmap/point_cloud.ply) · [Trajectories](colmap/trajectories.csv)

The animation shows the COLMAP reconstruction, three UAV trajectories and semantic observations.
The binary little-endian PLY contains 89,053 RGB points.
Each point falls within the 1st–99th percentile bounds on all three axes
of the original 93,270-point reconstruction.

| UAV | Color | Retained poses | Selection |
| --- | --- | ---: | --- |
| 1 | Yellow | 56 | Pose 50 through 105 |
| 2 | Blue | 175 | All registered poses except 105 |
| 3 | Red | 123 | All registered poses |

The CSV and PLY share the original COLMAP frame and arbitrary scale.
Connect rows in order within each UAV. Pose IDs retain gaps in registration.
The CSV retains the source quaternion in `qx, qy, qz, qw` order.
`time_s` is relative to each flight's video start.

## QA evaluation

Follow the [PMAS setup](../../README.md#evaluate-pmas), then run from the repository root
with a new output directory.

```bash
bash multi_agent_question_answering/scripts/run_pmas.sh runs/pmas_qa
```

The script evaluates [20 questions](qa/questions.json) against a copy of
[memory.db](qa/memory.db). The database contains 40 observations per UAV,
embedded with `mixedbread-ai/mxbai-embed-large-v1`. The [metadata](qa/memory.json)
records the model, time offset and source caption hash.

All ten presence questions have YES as the reference answer. For the ten
Where questions, the predicted camera XY position must be within one COLMAP
unit of the reference. Scoring assumes 1 m per unit without metric calibration.

## Benchmark memory

[Captions](captions/captions.jsonl) · Scene graphs [UAV 1](scene_graph/uav1.json) · [UAV 2](scene_graph/uav2.json) · [UAV 3](scene_graph/uav3.json)

Qwen3-VL 8B described five views per pose across 600 images, yielding 40
memories per UAV. The database uses `caption` with a `[UAV N]` prefix.
Eight poses include additional descriptions from ten views selected for the QA targets. Those records also
retain the original five-view text in `scene_caption`.

Join captions and graph observations by `group_id`. Caption `position`
stores `[x, y, yaw]` in the COLMAP frame with yaw in radians and a separate
`z`. Graph coordinates locate the observing camera. Observations include
poses omitted from the trajectory CSV.

## Resource allocation

The [MemCen benchmark](../../resource_allocation/README.md) uses the 120
caption positions to simulate channels. [Payloads and settings](resource_allocation/payloads.json)
define the transmission requirements and trial schedule.
[GAE scores](gae/gae_scores.json) provide the QoM weights for UAV selection.
After the uploads, the [QA table](qa/qa_table.json) gives the measured
accuracy for the resulting set of UAV memories.
