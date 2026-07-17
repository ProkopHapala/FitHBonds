#!/usr/bin/env bash

# Sequential production driver for the supported homopair scans.

set -u -o pipefail

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
runner="$repo_dir/scripts/run_hbond_varpro_scan.sh"
workers="${workers:-16}"
task="${task:-all}"
task_label="${task_label:-v3}"
log_dir="$repo_dir/work/batch_logs"
log_file="$log_dir/all-homopairs-${task_label}.log"

mkdir -p "$log_dir"
exec > >(tee -a "$log_file") 2>&1

systems=(
    C4H3NO2-C4H3NO2
    CH2NH-CH2NH
    H2O-H2O
    HBr-HBr
    HCl-HCl
    HCN-HCN
    HCONH2-HCONH2
    HCOOH-HCOOH
    HF-HF
    NH3-NH3
)

failed=0
for sysname in "${systems[@]}"; do
    printf '=== %s started %s ===\n' "$sysname" "$(date)"
    if sysname="$sysname" workers="$workers" task="$task" task_label="$task_label" "$runner"; then
        printf '=== %s finished %s ===\n' "$sysname" "$(date)"
    else
        printf '=== %s FAILED %s ===\n' "$sysname" "$(date)" >&2
        failed=1
    fi
done

printf '=== all homopairs finished %s ===\n' "$(date)"
exit "$failed"
