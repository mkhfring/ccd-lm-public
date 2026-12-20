# Sourced at the top of every job script. No-op unless the job was submitted by submit_twin.sh.
# The first twin to start takes the lock and cancels its sibling (same unique job name);
# a twin that starts after the lock exists exits immediately without doing any work.
if [ -n "${TWIN_LOCK:-}" ]; then
  if mkdir "$TWIN_LOCK" 2>/dev/null; then
    echo "$SLURM_JOB_ID ${SLURM_JOB_ACCOUNT:-?} $(date -Is)" > "$TWIN_LOCK/winner"
    for id in $(squeue -u "$USER" -h -n "$SLURM_JOB_NAME" -o %i); do
      if [ "$id" != "$SLURM_JOB_ID" ]; then
        scancel "$id" && echo "twin guard: cancelled sibling $id" || echo "twin guard: could not cancel $id"
      fi
    done
    true  # never let the guard's last status trip `set -e` in the job script
  else
    echo "twin guard: sibling $(cat "$TWIN_LOCK/winner" 2>/dev/null) already running; exiting"
    exit 0
  fi
fi
