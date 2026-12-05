#!/usr/bin/env bash
# Relic input from existing CYAxiverse physical spectra (alternative to stages 2-3; no geometry or spectrum is computed).
# Entries with vacuum_validation.state = "VERIFY" are checked by the theta = 0 inertia scan on the potential stored in their
# file (CYAxiverse vmm environment, about 1 s per geometry); see engine/input/build_input_from_spectra.py and
# DATA_CONTRACTS.md. Writes WORK/relic_input (then run run_04_relic.sh and, optionally, run_05_theta.sh).
# Usage: engine/run_prepare_from_spectra.sh SPECTRA_LIST
source "$(dirname "$0")/common.sh"
[[ $# -eq 1 ]] || die "usage: $0 SPECTRA_LIST (schema cyaxiverse_relic_spectra/1)"
LIST="$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"; IN="$WORK/relic_input"; V="$WORK/vacuum_check"
require "$LIST"
[[ -e "$IN" || -e "$V" ]] && die "$IN or $V exists: refusing to overwrite a previous run"
mkdir -p "$V/data"
log "stage 0: spectra to verify by the theta = 0 inertia scan"
jana "$REPO/engine/input/prepare_inertia_scan.jl" "$LIST" "$V/data" "$V/verify_list.tsv"
SCAN=()
if (( $(wc -l < "$V/verify_list.tsv") > 1 )); then
  require_producer_toolchain             # VERIFY entries need CYAxiverse (inertia scan); DOCUMENTED-only input does not
  log "stage 0: theta = 0 inertia scan"
  CYAXIVERSE_DATA_DIR="$V/data" jvmm "$REPO/producers/vacuum/00_theta0_inertia_scan.jl" "$V/verify_list.tsv" "$V/data" "$V/inertia_scan.jsonl" \
      > "$WORK/logs/00_inertia_scan.log" 2>&1
  SCAN=(--inertia-scan "$V/inertia_scan.jsonl")
fi
log "stage 0: relic input"
"$PYTHON" "$REPO/engine/input/build_input_from_spectra.py" "$LIST" "$IN" ${SCAN[@]+"${SCAN[@]}"} | tee "$WORK/logs/00_build_input.log"
log "stage 0 done"
