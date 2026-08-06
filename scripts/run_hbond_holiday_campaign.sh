#!/usr/bin/env bash

# Conservative two-week Morse campaign.  At two workers it schedules at most
# about 19,000 fits: ~5,400 coarse, ~13,000 axial local refinements, and ~640
# fractional mixed-start basin checks.

set -euo pipefail

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
runner="$repo_dir/scripts/run_hbond_varpro_scan.sh"
selector="$repo_dir/scripts/hbond_refine_campaign.py"
workers="${workers:-2}"
make_plots="${make_plots:-0}"
inputs_source="${inputs_source:?set inputs_source to the directory containing section XYZ files}"
inputs_dir="$repo_dir/work/staged_inputs"
export inputs_dir
log_dir="$repo_dir/work/batch_logs"
mkdir -p "$log_dir"
exec > >(tee -a "$log_dir/holiday-campaign-$(date +%Y%m%d-%H%M%S).log") 2>&1

systems=(
    C4H3NO2-C4H3NO2 CH2NH-CH2NH H2O-H2O HBr-HBr HCl-HCl
    HCN-HCN HCONH2-HCONH2 HCOOH-HCOOH HF-HF NH3-NH3
)

stage_system_inputs() {
    local sysname="$1" mol1 mol2 nfiles
    local -a rsync_args
    mol1=${sysname%%-*}
    mol2=${sysname#*-}

    rm -rf "$inputs_dir"
    mkdir -p "$inputs_dir"

    # The scan consumes only per-section XYZ files.  Do not stage all.xyz or
    # configurations belonging to other homo- or heteropairs.
    rsync_args=(
        -aLv --prune-empty-dirs
        "--include=${mol1}-??_${mol2}-??-?.xyz"
    )
    if [ "$mol1" != "$mol2" ]; then
        rsync_args+=("--include=${mol2}-??_${mol1}-??-?.xyz")
    fi
    rsync_args+=(--exclude='*' "$inputs_source/" "$inputs_dir/")
    rsync "${rsync_args[@]}"

    nfiles=$(find "$inputs_dir" -maxdepth 1 -type f -name '*.xyz' | wc -l)
    if [ "$nfiles" -eq 0 ]; then
        printf 'ERROR: no staged XYZ sections for %s from %s\n' "$sysname" "$inputs_source" >&2
        return 1
    fi
    printf '=== staged %s input sections for %s ===\n' "$nfiles" "$sysname"
}

# Stage 0: 540 fits per system.  Morse is the only baseline currently
# available through the linear variable-projection API.  Ecut and SRcut stay
# as independent branches; kMorse is refined from its physical centre below.
for sysname in "${systems[@]}"; do
    outdir="$repo_dir/work/hbond_varpro/$sysname"
    stage_system_inputs "$sysname"
    for h_kind in 1 2; do
        for energy_cut in 2 5; do
            for k_morse in 1.7; do
                task_label="holiday0__HcorrH${h_kind}__Ecut${energy_cut}__k${k_morse//./p}"
                printf '=== stage 0 %s H%i Ecut=%s k=%s: %s ===\n' "$sysname" "$h_kind" "$energy_cut" "$k_morse" "$(date)"
                sysname="$sysname" workers="$workers" task=fit reference_models=0 \
                    task_label="$task_label" h_kind="$h_kind" h_scales=0.20 \
                    energy_cut="$energy_cut" k_morse="$k_morse" \
                    basis='sr1 sr2 sr3 sr4 sr5 sr6 sr7 sr8' \
                    lepairs_values='0.8 1.0 1.2' r0_values='0.5 1.0' cutoff_values='3 5 7' \
                    "$runner"
            done
        done
    done
    sysname="$sysname" task=rank "$runner"

    # Stages 1--2 preserve every (Hcorr, SR, Ecut, SRcut) branch and use two
    # bounded axial refinements of L, kMorse, and R0.  This replaces a costly
    # Cartesian product while keeping the discrete branch diagnostics intact.
    stage1="$outdir/holiday-stage1.sh"
    python3 "$selector" refine --results "$outdir/results" --prefix holiday0__ --sysname "$sysname" \
        --runner "$runner" --workers "$workers" --max-families -1 --next-prefix holiday1 \
        --l-step 0.10 --r-step 0.25 --k-step 0.10 --output "$stage1"
    printf '=== stage 1 %s: %s ===\n' "$sysname" "$(date)"
    "$stage1"
    sysname="$sysname" task=rank "$runner"

    stage2="$outdir/holiday-stage2.sh"
    python3 "$selector" refine --results "$outdir/results" --prefix holiday1__ --sysname "$sysname" \
        --runner "$runner" --workers "$workers" --max-families -1 --next-prefix holiday2 \
        --l-step 0.05 --r-step 0.125 --k-step 0.05 --output "$stage2"
    printf '=== stage 2 %s: %s ===\n' "$sysname" "$(date)"
    "$stage2"
    sysname="$sysname" task=rank "$runner"

    # Stage 3: fractional low/high starts for every atomic and Epair factor,
    # reserved for the eight strongest branches after geometric refinement.
    stage3="$outdir/holiday-stage3.sh"
    python3 "$selector" restart --results "$outdir/results" --prefix holiday2__ --sysname "$sysname" \
        --runner "$runner" --workers "$workers" --max-families 8 --next-prefix holiday3 --output "$stage3"
    printf '=== stage 3 %s: %s ===\n' "$sysname" "$(date)"
    "$stage3"
    sysname="$sysname" task=rank "$runner"

    # Plot locally after staging the compact result archives back from scratch.
    if [ "$make_plots" = 1 ]; then
        sysname="$sysname" workers="$workers" task=plot "$runner"
    fi
    rm -rf "$inputs_dir"
done

printf '=== holiday campaign completed %s ===\n' "$(date)"
