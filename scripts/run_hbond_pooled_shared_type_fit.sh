#!/usr/bin/env bash

# Stage 06: one genuine pooled fit.  Equal atom/Epair type labels share the
# same factors across every supplied homopair; only the nonlinear setting is
# common to all systems in a single invocation.
set -euo pipefail

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
inputs_dir="${inputs_dir:-$repo_dir/inputs}"
data_dir="$repo_dir/data/hbond"
outdir="${outdir:-$repo_dir/work/06-pooled_shared_type_fit}"
systems="${systems:-C4H3NO2-C4H3NO2 CH2NH-CH2NH H2O-H2O HBr-HBr HCl-HCl HCN-HCN HCONH2-HCONH2 HCOOH-HCOOH HF-HF NH3-NH3}"
workers="${workers:-2}"
task="${task:-all}"
h_kind="${h_kind:-1}"
h_scale="${h_scale:-0.20}"
basis="${basis:-sr1}"
lepairs_values="${lepairs_values:-1.00}"
r0_values="${r0_values:-0.50}"
cutoff_values="${cutoff_values:-3.00}"
k_morse="${k_morse:-1.70}"
energy_cut="${energy_cut:-5.00}"
label="${label:-pooled}"

active_types_for_molecule() {
    case "$1" in
        C4H3NO2) printf '%s\n' 'N_3 H_N O_2' ;; C4H5N) printf '%s\n' 'N_R H_N' ;;
        C5H5N) printf '%s\n' 'N_R' ;; CH2NH) printf '%s\n' 'N_2 H_N' ;;
        CH2O) printf '%s\n' 'O_2' ;; H2O) printf '%s\n' 'O_3 H_O' ;;
        HBr) printf '%s\n' 'Br H_Br' ;; HCl) printf '%s\n' 'Cl H_Cl' ;;
        HCN) printf '%s\n' 'N_1 H_C1' ;; HCONH2) printf '%s\n' 'O_2 N_3 H_N' ;;
        HCOOH) printf '%s\n' 'O_2 O_3 H_O' ;; HF) printf '%s\n' 'F_ H_F' ;;
        NH3) printf '%s\n' 'N_3 H_N' ;;
        *) printf 'ERROR: no active-type mapping for %s\n' "$1" >&2; return 1 ;;
    esac
}

sections=(); active_types=(); gauges=()
declare -A seen_types=() seen_gauges=() h_signs=()
for sysname in $systems; do
    mol1=${sysname%%-*}; mol2=${sysname#*-}
    shopt -s nullglob
    files=("$inputs_dir"/"$mol1"-??_"$mol2"-??-?.xyz)
    if [ "$mol1" != "$mol2" ]; then files+=("$inputs_dir"/"$mol2"-??_"$mol1"-??-?.xyz); fi
    shopt -u nullglob
    [ "${#files[@]}" -gt 0 ] || { printf 'ERROR: no sections for %s\n' "$sysname" >&2; exit 1; }
    for file in "${files[@]}"; do sections+=(--section "$(basename "${file%.xyz}")"); done
    for molecule in "$mol1" "$mol2"; do
        gauge=""
        for atom_type in $(active_types_for_molecule "$molecule"); do
            sign=$(awk -v name="$atom_type" '$1 == name {print ($13 < 0 ? -1 : 1); exit}' "$data_dir/AtomTypes.dat")
            [ -n "$sign" ] || { printf 'ERROR: missing H sign for %s\n' "$atom_type" >&2; exit 1; }
            h_signs[$atom_type]=$sign
            [ -z "${seen_types[$atom_type]:-}" ] && { active_types+=("$atom_type"); seen_types[$atom_type]=1; }
            [ "$sign" -gt 0 ] && [ -z "$gauge" ] && gauge=$atom_type
        done
        [ -n "$gauge" ] || gauge=$(active_types_for_molecule "$molecule" | head -1)
        [ -z "${seen_gauges[$gauge]:-}" ] && { gauges+=("$gauge"); seen_gauges[$gauge]=1; }
    done
done

if [ "$task" = rank ]; then
    python3 "$repo_dir/scripts/hbond_varpro_scan.py" --task rank --outdir "$outdir"
    exit
fi

hargs=(); fixargs=()
for atom_type in "${active_types[@]}"; do
    if [ "${h_signs[$atom_type]}" -lt 0 ]; then value="-$h_scale"; else value="$h_scale"; fi
    hargs+=(--h "$atom_type=$value")
done
for atom_type in "${gauges[@]}"; do
    if [ "${h_signs[$atom_type]}" -lt 0 ]; then value="-$h_scale"; else value="$h_scale"; fi
    fixargs+=(--fix-h "$atom_type=$value")
done

mkdir -p "$outdir"
python3 "$repo_dir/scripts/hbond_varpro_scan.py" "${sections[@]}" "${hargs[@]}" "${fixargs[@]}" \
    --task "$task" --outdir "$outdir" --label "${label}__HcorrH${h_kind}" --workers "$workers" \
    --basis "$basis" --lepairs-values "$lepairs_values" --r0-values "$r0_values" --cutoff-values "$cutoff_values" \
    --h-kind "$h_kind" --k-morse "$k_morse" --energy-cut "$energy_cut" \
    --input-dir "$inputs_dir" --atom-types "$data_dir/AtomTypes.dat" --element-types "$data_dir/ElementTypes.dat"
