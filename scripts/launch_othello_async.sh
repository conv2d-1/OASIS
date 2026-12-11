#!/usr/bin/env bash
set -euo pipefail
umask 077

if (( $# < 2 )) || [[ ! "$1" =~ ^[a-zA-Z0-9_-]+$ ]]; then
    echo "Usage: bash scripts/launch_othello_async.sh SESSION CHECKPOINT_DIR [TRAIN_FLAGS...]" >&2
    exit 2
fi

session=$1
output=$2
shift 2
if [[ -z "${CUDA_VISIBLE_DEVICES:-}" || "$CUDA_VISIBLE_DEVICES" == *,* ]]; then
    echo "Set CUDA_VISIBLE_DEVICES to one allocated GPU before launch" >&2
    exit 2
fi
if tmux has-session -t "=$session" 2>/dev/null; then
    echo "Session already exists: $session" >&2
    exit 1
fi

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
python=$(command -v python)
mkdir -p "$output"
output=$(cd "$output" && pwd)

# Preserve the selected GPU and interpreter when attaching to an existing tmux server.
printf -v command '%q ' env "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES" \
    "$python" -u -m scripts.train_othello_async "$@" --checkpoint-dir "$output"
printf -v stderr_path '%q' "$output/train.stderr"
tmux new-session -d -c "$root" -s "$session" "exec $command >/dev/null 2>>$stderr_path"
printf 'Session: %s\nMetrics: %s/train.jsonl\n' "$session" "$output"
