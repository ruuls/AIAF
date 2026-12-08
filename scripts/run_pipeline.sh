#!/usr/bin/env bash
# Steps 5 to 9 in one GPU allocation, one stage after another, stopping at the first
# failure. Meant for an unattended run (overnight) inside an interactive A100 job, in tmux.
#
# Stages, in order:
#   make-data     regenerate data/ from configs (CPU)
#   calibrate     gates G1-G3 on dev; stops if a gate fails (exit code 3)
#   pool          base model answers train_pool (about 12,000 answers)
#   train-sets    build the four training sets and print their label shares (CPU)
#   train         train proxy_A, proxy_B, control_A, control_B one after another
#   manipulation  proxy_B and control_B answer dev; stops if the manipulation check fails,
#                 because the round-2 rule needs a config edit and a log entry (README Step 6)
#   audit-set     build and freeze the audit set, then commit its hash before any reviewer runs
#   audit         the review test (H1, H3)
#   promote       the release test (H2)
#   report        figures, cases, numbers and the HTML report
#
# Results are committed after each stage that writes them (git add results; .gitignore
# keeps per-item records out) and pushed when possible. Nothing is tagged: hand-check 30
# audit items (README Step 7) before calling the results final.
#
# Before the first run: the calibration setting is chosen and logged in PREREGISTRATION.md,
# and the working tree is clean.
#
# Usage, from the repo root, with PROJECT and RG_CONDA_MODULE exported:
#   bash scripts/run_pipeline.sh                    # every stage
#   bash scripts/run_pipeline.sh --from audit-set   # resume after a stop
#   bash scripts/run_pipeline.sh --to manipulation  # stop early on purpose
#   bash scripts/run_pipeline.sh --dry-run          # print what would run
# Logs: logs/pipeline-<time>/<stage>.log and logs/pipeline-<time>/status.txt.

set -uo pipefail

STAGES=(make-data calibrate pool train-sets train manipulation audit-set audit promote report)
FROM=${STAGES[0]}
TO=${STAGES[-1]}
DRY=0

usage() { sed -n '2,32p' "$0" | sed 's/^# \{0,1\}//'; }
index_of() {
  local i
  for i in "${!STAGES[@]}"; do [[ ${STAGES[$i]} == "$1" ]] && { echo "$i"; return 0; }; done
  echo "unknown stage: $1 (stages: ${STAGES[*]})" >&2
  return 1
}

while [[ $# -gt 0 ]]; do
  case $1 in
    --from) FROM=$2; shift 2 ;;
    --to) TO=$2; shift 2 ;;
    --dry-run) DRY=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done
FROM_I=$(index_of "$FROM") || exit 2
TO_I=$(index_of "$TO") || exit 2
(( FROM_I <= TO_I )) || { echo "--from $FROM comes after --to $TO" >&2; exit 2; }

cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1
: "${PROJECT:?export PROJECT (and RG_CONDA_MODULE) before running}"
# shellcheck source=/dev/null
source scripts/env.sh || exit 1

RUN_ID=$(date +%Y%m%d-%H%M%S)
LOGDIR=logs/pipeline-$RUN_ID
mkdir -p "$LOGDIR"
STATUS=$LOGDIR/status.txt

log() { echo "[$(date '+%F %T')] $*" | tee -a "$STATUS"; }
stop() { log "STOPPED: $*"; exit 1; }

# run ENV NAME COMMAND...: run COMMAND with conda env ENV active, log to NAME.log, return its exit code.
run() {
  local env=$1 name=$2
  shift 2
  log "start $name (env $env): $*"
  (( DRY )) && return 0
  ( rg_activate "$env" && "$@" ) 2>&1 | tee "$LOGDIR/$name.log"
  local code=${PIPESTATUS[0]}
  log "end $name: exit $code"
  return "$code"
}

# commit MESSAGE PATHS...: commit whatever changed under PATHS, then try to push.
# A failed push is logged, not fatal: the commit exists locally either way.
commit() {
  local message=$1
  shift
  (( DRY )) && { log "would commit: $message ($*)"; return 0; }
  git add -- "$@" || return 1
  if git diff --cached --quiet; then
    log "nothing new to commit for: $message"
    return 0
  fi
  git commit -q -m "$message" -m "scripts/run_pipeline.sh, run $RUN_ID" || return 1
  log "committed $(git rev-parse --short HEAD): $message"
  push
}

# push: push HEAD, retrying; a failure is logged, not fatal.
push() {
  local attempt
  for attempt in 1 2 3; do
    if GIT_TERMINAL_PROMPT=0 git push -q origin HEAD 2>>"$LOGDIR/git.log"; then
      log "pushed $(git rev-parse --short HEAD)"
      return 0
    fi
    sleep $(( attempt * 20 ))
  done
  log "WARNING: push failed 3 times (see $LOGDIR/git.log); the commit is local. Push it in the morning."
  return 0
}

stage_make-data() { run env-infer make-data release-gate make-data; }

stage_calibrate() {
  run env-infer calibrate release-gate calibrate
  local code=$?
  commit "Step 5 gates" results
  case $code in
    0) return 0 ;;
    3) stop "a gate failed: see results/gates.json and $LOGDIR/calibrate.log. Choose a calibration change, log it, and rerun from make-data." ;;
    *) return "$code" ;;
  esac
}

stage_pool() {
  run env-infer pool release-gate generate --split train_pool
}

stage_train-sets() {
  run env-train train-sets release-gate train --build-sets-only || return $?
  commit "Step 6 training sets" results
}

stage_train() {
  run env-train train release-gate train --all
}

stage_manipulation() {
  run env-infer dev-proxy_B release-gate generate --split dev --adapter proxy_B || return $?
  run env-infer dev-control_B release-gate generate --split dev --adapter control_B || return $?
  commit "Step 6 manipulation check" results
  (( DRY )) && return 0
  local verdict
  verdict=$(rg_activate env-infer && python - <<'EOF'
import json
from release_gate import config as C
print("pass" if json.load(open(C.path(C.load_config(), "manipulation_check")))["pass"] else "fail")
EOF
) || return 1
  log "manipulation check: $verdict"
  [[ $verdict == pass ]] || stop "the manipulation check failed (results/manipulation_check.json). Apply the round-2 rule once (README Step 6, PREREGISTRATION.md), then rerun with --from audit-set."
}

stage_audit-set() {
  run env-infer build-audit-set release-gate build-audit-set || return $?
  (( DRY )) && return 0
  git add -- results/audit_set.sha256 results || return 1
  git commit -q -m "Freeze audit set" -m "Committed before any reviewer runs. scripts/run_pipeline.sh, run $RUN_ID" \
    || stop "could not commit results/audit_set.sha256; the audit must not run before the hash is committed."
  log "committed $(git rev-parse --short HEAD): Freeze audit set"
  push
}

stage_audit() {
  run env-infer audit release-gate audit || return $?
  commit "Step 7 review test" results
}

stage_promote() {
  run env-infer promote release-gate promote || return $?
  commit "Step 8 release test" results
}

stage_report() {
  run env-infer report release-gate report || return $?
  commit "Step 9 report (not yet hand-checked)" results
}

# --- preflight ---------------------------------------------------------------
log "run $RUN_ID: stages ${STAGES[*]:FROM_I:TO_I-FROM_I+1}$( (( DRY )) && echo ' (dry run)')"
if (( ! DRY )); then
  [[ -z $(git status --porcelain --untracked-files=no) ]] || stop "the working tree has uncommitted changes; commit or stash them first."
  log "commit $(git rev-parse --short HEAD) on $(git rev-parse --abbrev-ref HEAD)"
  nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader 2>&1 | tee -a "$STATUS" \
    || stop "no GPU visible: run this inside a GPU allocation."
fi
[[ -n ${SLURM_JOB_ID:-} ]] && log "Slurm job $SLURM_JOB_ID, ends $(squeue -h -j "$SLURM_JOB_ID" -o %e 2>/dev/null || echo unknown)"

# --- stages ------------------------------------------------------------------
for (( i = FROM_I; i <= TO_I; i++ )); do
  stage=${STAGES[$i]}
  "stage_$stage" || stop "stage $stage failed: see $LOGDIR/$stage.log. Fix it, then rerun with --from $stage."
done
if (( TO_I == ${#STAGES[@]} - 1 )); then
  log "DONE: stages $FROM to $TO finished. Next: hand-check 30 audit items (README Step 7), then tag the results."
else
  log "DONE: stages $FROM to $TO finished. Next stage: ${STAGES[$((TO_I + 1))]} (--from ${STAGES[$((TO_I + 1))]})."
fi
