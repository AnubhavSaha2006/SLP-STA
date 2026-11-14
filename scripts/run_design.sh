#!/bin/bash
# Run the full flow on one ICCAD'25 Problem C design (inside the Docker image):
#   1. clock-tree synthesis with OpenROAD (skipped for ariane: ideal clock in its SDC, as in the contest)
#   2. the LP sizer (SLP-STA: T stage for timing, P stage for power), legalization, DEF + changelist
#   3. the organizers' evaluation script on the result, and an independent re-check (iccad_verify.py)
# Usage: bash scripts/run_design.sh <design> [tag]        designs: aes des ac97_top aes_cipher_top pci_bridge32 ariane
set -e
d=${1:?design}; tag=${2:-final}
ROOT=$(dirname "$(dirname "$(readlink -f "$0")")")
RUNS=${SLP_RUNS:-$ROOT/runs}; mkdir -p "$RUNS/$d"
export SLP_RUNS=$RUNS ICCAD_DATA=${ICCAD_DATA:-$ROOT/data}
# the settings of every reported run (the "fast" setting; see README)
export SLP_T_NO_VTUP=1 SLP_GUARD_CONE=1 SLP_LEGAL_GUARD=1 SLP_ARGS=p_both=0 SLP_T_SCOPE=10 SLP_STOP_FRAC=0.05 \
       SLP_PART=8 SLP_LIGHT_MEASURE=1 STA_THREADS=8 SLP_PROCS_TIMING=1 SLP_PROCS_MIN=3000 CTS_QUIET=1
if [ "$d" = ariane ]; then export SLP_START=orig SLP_PROCS=2; else export SLP_PROCS=4; fi
t0=$(date +%s)
if [ "$d" != ariane ]; then
  echo "[$(date +%T)] $d: CTS"
  bash "$ROOT/src/run_or.sh" iccad_cts.py "$d" cts > "$RUNS/$d/cts.log" 2>&1
  grep -o "CTS DONE.*" "$RUNS/$d/cts.log" || { echo "CTS failed, see $RUNS/$d/cts.log"; exit 1; }
fi
echo "[$(date +%T)] $d: sizer (log: $RUNS/$d/$tag.log)"
bash "$ROOT/src/run_or.sh" profile_lp.py "$d" "$tag" > "$RUNS/$d/$tag.log" 2>&1 || true
grep -q "OFFICIAL EVAL" "$RUNS/$d/$tag.log" || { echo "sizer failed, see $RUNS/$d/$tag.log"; exit 1; }
t1=$(date +%s)
echo "[$(date +%T)] $d: independent verification"
python3 "$ROOT/src/iccad_verify.py" compare "$d" "$RUNS/$d/slp_$tag" > "$RUNS/$d/${tag}_verify.log" 2>&1 || true
python3 "$ROOT/scripts/summary.py" "$d" "$tag" $((t1 - t0))
