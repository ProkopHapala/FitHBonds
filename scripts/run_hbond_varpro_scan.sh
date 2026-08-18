#!/usr/bin/env bash

# Headless variable-projection scan.  This wrapper is deliberately
# self-contained: it derives sections and active types from the local inputs.

set -euo pipefail

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
inputs_dir="${inputs_dir:-$repo_dir/inputs}"
hbond_data_dir="$repo_dir/data"

sysname="${sysname:-H2O-H2O}"
k_morse="${k_morse:-1.7}"
vdw="${vdw:-morse}"
h_kind="${h_kind:-1}"
h_scales="${h_scales:-0.20}"
# Optional explicit start vector.  Values are signed and space-separated, e.g.
# h_start_values='O_3=-0.2 H_O=2.0' epair_start_values='E_O_3=-0.05 E_H_O=0.5'.
# When present it supersedes h_scales for this invocation.
h_start_values="${h_start_values:-}"
epair_start_values="${epair_start_values:-}"
start_label="${start_label:-}"
lepairs_values="${lepairs_values:-0.80 1.00 1.20}"
# SR9 is identical to SR3 (sech times the same smooth cutoff), so do not scan it.
basis="${basis:-sr1 sr2 sr3 sr4 sr5 sr6 sr7 sr8}"
r0_values="${r0_values:-0.5 1.0 1.5 2.0}"
cutoff_values="${cutoff_values:-3.0 5.0}"
energy_cut="${energy_cut:-5.0}"
weight_alpha="${weight_alpha:-4.0}"
weight_amplitude="${weight_amplitude:-1.0}"
minimum_window="${minimum_window:-1.0}"
workers="${workers:-2}"
epair_only="${epair_only:-0}"
reference_models="${reference_models:-1}"
task_label="${task_label:-v3}"
if [ -z "${outdir:-}" ]; then
    outdir="$repo_dir/work/hbond_varpro/$sysname"
fi
task="${task:-all}"
best_n="${best_n:-24}"

system_sections() {
    local mol1 mol2 pattern file
    if [ "$sysname" = 'H2O-A1_H2O-D1-y' ]; then
        printf '%s\n' 'H2O-A1_H2O-D1-y'
        return
    fi
    if [[ "$sysname" != *-* ]]; then
        printf 'ERROR: sysname=%s must have the form molecule1-molecule2\n' "$sysname" >&2
        return 1
    fi
    mol1=${sysname%%-*}
    mol2=${sysname#*-}
    local patterns=("$inputs_dir/$mol1-??_$mol2-??-?.xyz")
    if [ "$mol1" != "$mol2" ]; then
        patterns+=("$inputs_dir/$mol2-??_$mol1-??-?.xyz")
    fi
    local files=()
    shopt -s nullglob
    for pattern in "${patterns[@]}"; do files+=( $pattern ); done
    shopt -u nullglob
    if [ "${#files[@]}" -eq 0 ]; then
        printf 'ERROR: no input sections found for %s in %s\n' "$sysname" "$inputs_dir" >&2
        return 1
    fi
    for file in "${files[@]}"; do basename "${file%.xyz}"; done | sort
}

active_types_for_molecule() {
    case "$1" in
        C4H3NO2) printf '%s\n' 'N_3 H_N O_2' ;;
        C4H5N)   printf '%s\n' 'N_R H_N' ;;
        C5H5N)   printf '%s\n' 'N_R' ;;
        CH2NH)   printf '%s\n' 'N_2 H_N' ;;
        CH2O)    printf '%s\n' 'O_2' ;;
        H2O)     printf '%s\n' 'O_3 H_O' ;;
        HBr)     printf '%s\n' 'Br H_Br' ;;
        HCl)     printf '%s\n' 'Cl H_Cl' ;;
        HCN)     printf '%s\n' 'N_1 H_C1' ;;
        HCONH2)  printf '%s\n' 'O_2 N_3 H_N' ;;
        HCOOH)   printf '%s\n' 'O_2 O_3 H_O' ;;
        HF)      printf '%s\n' 'F_ H_F' ;;
        NH3)     printf '%s\n' 'N_3 H_N' ;;
        *) printf 'ERROR: no active-type mapping for molecule %s\n' "$1" >&2; return 1 ;;
    esac
}

system_active_types() {
    local mol1 mol2 atom_type
    if [ "$sysname" = 'H2O-A1_H2O-D1-y' ]; then
        printf '%s\n' 'O_3' 'H_O'
        return
    fi
    mol1=${sysname%%-*}
    mol2=${sysname#*-}
    declare -A seen=()
    for atom_type in $(active_types_for_molecule "$mol1") $(active_types_for_molecule "$mol2"); do
        if [ -z "${seen[$atom_type]:-}" ]; then
            seen[$atom_type]=1
            printf '%s\n' "$atom_type"
        fi
    done
}

sections=()
while IFS= read -r section; do sections+=(--section "$section"); done < <(system_sections)
active_types=()
while IFS= read -r atom_type; do active_types+=("$atom_type"); done < <(system_active_types)
if [ "${#active_types[@]}" -eq 0 ]; then
    printf 'ERROR: no active atom types for %s\n' "$sysname" >&2
    exit 1
fi

declare -A h_signs=()
gauge_type=""
for atom_type in "${active_types[@]}"; do
    h_sign=$(awk -v name="$atom_type" '$1 == name { print ($13 < 0.0 ? -1 : 1); exit }' "$hbond_data_dir/AtomTypes.dat")
    if [ -z "$h_sign" ]; then
        printf 'ERROR: no H parameter found for atom type %s\n' "$atom_type" >&2
        exit 1
    fi
    h_signs[$atom_type]=$h_sign
    if [ "$h_sign" -gt 0 ] && [ -z "$gauge_type" ]; then gauge_type="$atom_type"; fi
done
if [ -z "$gauge_type" ]; then gauge_type="${active_types[0]}"; fi

mode_args=()
if [ "$epair_only" = 1 ]; then mode_args+=(--epair-only); fi
if [ "$reference_models" = 1 ]; then mode_args+=(--include-hcorr-only --include-baseline); fi

if [ "$task" = fit ] || [ "$task" = all ]; then
if [ -n "$h_start_values" ]; then
    h_start_sets=("$h_start_values")
else
    h_start_sets=()
    for h_scale in $h_scales; do h_start_sets+=("$h_scale"); done
fi
for start_set in "${h_start_sets[@]}"; do
    h_args=()
    if [ -n "$h_start_values" ]; then
        declare -A explicit_h=()
        for item in $start_set; do
            atom_type=${item%%=*}
            explicit_h[$atom_type]=${item#*=}
        done
        for atom_type in "${active_types[@]}"; do
            if [ -z "${explicit_h[$atom_type]:-}" ]; then
                printf 'ERROR: explicit start is missing active type %s\n' "$atom_type" >&2
                exit 1
            fi
            h_args+=(--h "$atom_type=${explicit_h[$atom_type]}")
        done
        h_scale=${explicit_h[$gauge_type]}
        label="${task_label}__${start_label:-Hcustom}"
    else
        h_scale=$start_set
        for atom_type in "${active_types[@]}"; do
            if [ "${h_signs[$atom_type]}" -lt 0 ]; then
                h_args+=(--h "$atom_type=-$h_scale")
            else
                h_args+=(--h "$atom_type=$h_scale")
            fi
        done
        label="${task_label}__H${h_scale//-/m}"
    fi
    if [ "$h_kind" != 1 ]; then label="${task_label}__HcorrH${h_kind}__H${h_scale//-/m}"; fi
    if [ -n "$h_start_values" ] && [ "$h_kind" != 1 ]; then label="${task_label}__HcorrH${h_kind}__${start_label:-Hcustom}"; fi
    label="${label//./p}"
    printf '=== %s: H start %s, fixed gauge %s ===\n' "$sysname" "$start_set" "$gauge_type"
    epair_args=()
    for item in $epair_start_values; do epair_args+=(--epair "$item"); done
    python3 "$repo_dir/scripts/hbond_varpro_scan.py" \
        "${sections[@]}" "${h_args[@]}" "${epair_args[@]}" --fix-h "$gauge_type=$h_scale" \
        --lepairs-values "$lepairs_values" --basis "$basis" \
        --r0-values "$r0_values" --cutoff-values "$cutoff_values" \
        --label "$label" --outdir "$outdir" --k-morse "$k_morse" --vdw "$vdw" \
        --h-kind "$h_kind" \
        --energy-cut "$energy_cut" --minimum-window "$minimum_window" \
        --weight-alpha "$weight_alpha" --weight-amplitude "$weight_amplitude" \
        --input-dir "$inputs_dir" \
        --atom-types "$hbond_data_dir/AtomTypes.dat" \
        --element-types "$hbond_data_dir/ElementTypes.dat" \
        --workers "$workers" --task fit "${mode_args[@]}"
done
fi

if [ "$task" = rank ] || [ "$task" = all ]; then
    python3 "$repo_dir/scripts/hbond_varpro_scan.py" \
        --task rank --outdir "$outdir"
fi

if [ "$task" = plot ] || [ "$task" = all ]; then
    export MPLCONFIGDIR="${TMPDIR:-/tmp}/matplotlib-hbond-$$"
    mkdir -p "$MPLCONFIGDIR"
    trap 'rm -rf "$MPLCONFIGDIR"' EXIT
    python3 "$repo_dir/scripts/plot_hbond_varpro.py" \
        --results-dir "$outdir/results" --ranking "$outdir/ranking.dat" \
        --outdir "$outdir/plots" --input-dir "$inputs_dir" --best-n "$best_n" --workers "$workers"
fi
