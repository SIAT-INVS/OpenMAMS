#!/usr/bin/env bash
# Run the bundled four-UAV recording through satellite delivery and QA.
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
sample="$root/multi_agent_question_answering/examples/town04"
if [[ $# -ne 1 ]]; then
    echo "Usage: bash $0 NEW_OUTPUT_DIRECTORY" >&2
    exit 2
fi
output="$1"
mkdir -p -- "$(dirname -- "$output")"
mkdir -- "$output"

bash "$root/ntn/scripts/run_backhaul.sh" "$output/backhaul"
openmams-ntn replay --data "$sample" --backhaul "$output/backhaul/effective" \
    --scheduler 'Proportional Fair' --deadline-s 30 --output "$output/received"
openmams-qa build --data "$output/received" --interval 0 --output "$output/memory"
openmams-qa ask --db "$output/memory/memory.db" --uavs 1 2 3 4 \
    --question 'Which UAVs observed a green car?' --output "$output/answer.json"
openmams-qa evaluate --db "$output/memory/memory.db" --uavs 1 2 3 4 \
    --questions "$sample/questions.json" --output "$output/evaluation.json"
