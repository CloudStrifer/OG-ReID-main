#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'HELP'
Usage: bash dist_train_meta.sh [GPUS] [NUM_GPUS] [PORT] [CONFIG] [TRAIN_ARGS...]

Launch the unified training entry on one Ubuntu host with torch.distributed.run.

  GPUS       Comma-separated, distinct GPU indices (default: 0,1).
  NUM_GPUS   Number of processes; must equal the GPU count (default: 2).
  PORT       Local rendezvous port, 1-65535 (default: 29500).
  CONFIG     Unified JSON configuration (default: configs/ablations/full_fmeg.json).
  TRAIN_ARGS Additional train_baseline.py arguments after all four positions.

Examples:
  bash dist_train_meta.sh 0,1 2 29500 configs/ablations/full_fmeg.json --output logs/full_fmeg
  bash dist_train_meta.sh 0 1 29501 configs/ablations/global.json --smoke --max-steps 2

Set PYTHON to the Python executable in the activated server environment, or use
the default "python". Paths containing spaces are supported. --help/-h exits
without invoking Python. Legacy YAML/train_meta.py options are not supported;
use the unified JSON configs and train_baseline.py arguments.
HELP
}

fail() {
    printf 'ERROR: %s\n' "$*" >&2
    exit 2
}

for argument in "$@"; do
    if [[ "$argument" == "--help" || "$argument" == "-h" ]]; then
        usage
        exit 0
    fi
done

GPUS=${1:-0,1}
NUM_GPUS=${2:-2}
PORT=${3:-29500}
CONFIG=${4:-configs/ablations/full_fmeg.json}
if (( $# > 4 )); then
    shift 4
else
    shift "$#"
fi

PROJECT_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd -- "$PROJECT_ROOT"

[[ "$NUM_GPUS" =~ ^[1-9][0-9]*$ ]] || fail "NUM_GPUS must be a positive integer."
[[ "$PORT" =~ ^[1-9][0-9]{0,4}$ ]] || fail "PORT must be an integer from 1 to 65535."
(( 10#$PORT <= 65535 )) || fail "PORT must be an integer from 1 to 65535."
[[ "$GPUS" != ,* && "$GPUS" != *, && "$GPUS" != *,,* ]] || fail "GPUS must list distinct GPU indices separated by commas."
IFS=',' read -r -a GPU_INDICES <<< "$GPUS"
SEEN_GPU_INDICES=,
for gpu in "${GPU_INDICES[@]}"; do
    [[ "$gpu" =~ ^(0|[1-9][0-9]*)$ ]] || fail "GPUS must contain nonnegative GPU indices, for example 0,1."
    [[ "$SEEN_GPU_INDICES" != *",$gpu,"* ]] || fail "GPUS contains duplicate index: $gpu."
    SEEN_GPU_INDICES+="$gpu,"
done
[[ "$NUM_GPUS" == "${#GPU_INDICES[@]}" ]] || fail "NUM_GPUS must equal the number of visible GPUS entries."

case "${CONFIG,,}" in
    *.yaml|*.yml) fail "Legacy YAML is unsupported; use a unified JSON config, such as configs/ablations/full_fmeg.json." ;;
    *.json) ;;
    *) fail "CONFIG must be a unified JSON configuration file." ;;
esac
[[ -f "$CONFIG" ]] || fail "Configuration file does not exist: $CONFIG."
PYTHON=${PYTHON:-python}
command -v -- "$PYTHON" >/dev/null 2>&1 || fail "Python executable was not found: $PYTHON."

export CUDA_VISIBLE_DEVICES="$GPUS"
exec "$PYTHON" -m torch.distributed.run \
    --nnodes=1 \
    --node_rank=0 \
    --nproc_per_node="$NUM_GPUS" \
    --master_addr=127.0.0.1 \
    --master_port="$PORT" \
    "$PROJECT_ROOT/train_baseline.py" \
    --config "$CONFIG" \
    --device cuda \
    "$@"
