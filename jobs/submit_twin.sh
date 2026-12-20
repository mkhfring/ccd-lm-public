#!/bin/bash
# Submit one job twice, under two accounts; the first to start cancels the other.
#   Nibi:   ACCOUNT_A + ACCOUNT_B (H100, gres as written in the job script)
#   Narval: ACCOUNT_C + ACCOUNT_A (A100 40 GB: every gpu:h100:N becomes gpu:a100:N)
# Usage: ./submit_twin.sh <name> [extra sbatch options...] -- <job script> [script args...]
# Prints: TWIN <unique-job-name> <first job id> <second job id>
# For a job that must wait for a twin pair, use --dependency=afterany:<id1>:<id2>
# (afterok would never fire, because one twin is always cancelled); the job script must
# then check that the expected output of the earlier job exists.
# Twins only guard each other on the same cluster (the lock is a folder on that cluster's disk).
set -euo pipefail
cd "$(dirname "$0")"
NAME="$1"; shift
OPTS=(); while [ "$1" != "--" ]; do OPTS+=("$1"); shift; done; shift
case "${CC_CLUSTER:-}" in
  narval)
    ACCOUNTS=(ACCOUNT_C ACCOUNT_A)
    # sbatch options on the command line override the script's #SBATCH lines
    for i in "${!OPTS[@]}"; do OPTS[$i]="${OPTS[$i]//gpu:h100:/gpu:a100:}"; done
    if ! printf '%s\n' "${OPTS[@]}" | grep -q -- '--gres='; then
      G=$(grep -m1 -oP '^#SBATCH --gres=gpu:h100:\K[0-9]+' "$1" || true)
      [ -n "$G" ] && OPTS+=("--gres=gpu:a100:$G")
    fi ;;
  *)
    ACCOUNTS=(ACCOUNT_A ACCOUNT_B) ;;
esac
TAG="${NAME}-$(date +%m%d%H%M%S)-$RANDOM"
LOCK="$PWD/locks/$TAG"
ids=()
for ACC in "${ACCOUNTS[@]}"; do
  id=$(sbatch --parsable --account="$ACC" --job-name="$TAG" --export=ALL,TWIN_LOCK="$LOCK" "${OPTS[@]}" "$@")
  ids+=("${id%%;*}")
done
echo "TWIN $TAG ${ids[0]} ${ids[1]}"
