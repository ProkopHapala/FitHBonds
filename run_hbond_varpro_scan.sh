#!/usr/bin/env bash

# Headless variable-projection scan.  The Python driver handles restartable
# nonlinear tasks; this wrapper derives systems, sections, and signed H starts.

set -euo pipefail

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
fit_dir="$(cd "$repo_dir/../.." && pwd)"
inputs_dir="$fit_dir/../REFERENCE/2-pairs_small_small/4-to_firecore/confs_wb97m"

sysname="${sysname:-H2O-H2O}"
k_morse="${k_morse:-1.7}"
h_scales="${h_scales:-0.20}"
lepairs_values="${lepairs_values:-0.80 1.00 1.20}"
basis="${basis:-sr1 sr2 sr3 sr4 sr5 sr6 sr7 sr8 sr9}"
r0_values="${r0_values:-0.5 1.0 1.5 2.0}"
cutoff_values="${cutoff_values:-3.0 5.0}"
energy_cut="${energy_cut:-5.0}"
minimum_window="${minimum_window:-1.0}"
workers="${workers:-2}"
epair_only="${epair_only:-0}"
task_label="${task_label:-v1}"
outdir="${outdir:-$repo_dir/hbond_varpro/$sysname}"

source "$fit_dir/01-set_inputs.sh"
source "$fit_dir/01-init_dofs.sh"
set_inputs "$inputs_dir"
iHB=1
iEP=0
# 01-init_dofs.sh predates `set -e` and uses arithmetic post-increments whose
# status is zero only after the first iteration.
set +e
init_dofs
set -e

sections=()
for xyz in $files_inputs; do
    sections+=(--section "${xyz%.xyz}")
done

if [ "${#dof_typenames[@]}" -eq 0 ]; then
    printf 'ERROR: no active Hcorr atom types for %s\n' "$sysname" >&2
    exit 1
fi

gauge_type=""
for atom_type in "${dof_typenames[@]}"; do
    if [[ "$atom_type" == H_* ]]; then
        gauge_type="$atom_type"
        break
    fi
done
if [ -z "$gauge_type" ]; then
    gauge_type="${dof_typenames[0]}"
fi

mode_args=()
if [ "$epair_only" = 1 ]; then
    mode_args+=(--epair-only)
fi

for h_scale in $h_scales; do
    h_args=()
    for atom_type in "${dof_typenames[@]}"; do
        if [[ "$atom_type" == H_* ]]; then
            h_args+=(--h "$atom_type=$h_scale")
        else
            h_args+=(--h "$atom_type=-$h_scale")
        fi
    done
    label="${task_label}__H${h_scale//-/m}"
    label="${label//./p}"
    printf '=== %s: H start %s, fixed gauge %s ===\n' "$sysname" "$h_scale" "$gauge_type"
    python3 "$repo_dir/tests/tFitREQ/hbond_varpro_scan.py" \
        "${sections[@]}" \
        "${h_args[@]}" \
        --fix-h "$gauge_type=$h_scale" \
        --lepairs-values "$lepairs_values" \
        --basis "$basis" \
        --r0-values "$r0_values" \
        --cutoff-values "$cutoff_values" \
        --label "$label" \
        --outdir "$outdir" \
        --k-morse "$k_morse" \
        --energy-cut "$energy_cut" \
        --minimum-window "$minimum_window" \
        --atom-types "$fit_dir/data/AtomTypes.dat" \
        --element-types "$fit_dir/data/ElementTypes.dat" \
        --workers "$workers" \
        "${mode_args[@]}"
done
