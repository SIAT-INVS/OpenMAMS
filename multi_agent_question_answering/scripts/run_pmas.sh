#!/usr/bin/env bash
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
sample="$root/dataset/PMAS/qa"
if [[ $# -ne 1 ]]; then
    echo "Usage: bash $0 NEW_OUTPUT_DIRECTORY" >&2
    exit 2
fi
output="$1"
mkdir -p -- "$(dirname -- "$output")"
mkdir -- "$output"

# Keep the bundled database unchanged when Milvus Lite opens it for writing.
mkdir -- "$output/memory"
cp -- "$sample/memory.db" "$sample/memory.json" "$output/memory/"
openmams-qa --config "$root/multi_agent_question_answering/scripts/pmas.json" \
    evaluate --db "$output/memory/memory.db" --uavs 1 2 3 \
    --questions "$sample/questions.json" --output "$output/evaluation.json"
