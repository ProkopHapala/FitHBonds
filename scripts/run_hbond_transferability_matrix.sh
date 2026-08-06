#!/usr/bin/env bash

# Stage 05: test settings selected in one homopair on every homopair.
set -euo pipefail

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
rank_root="${rank_root:-$repo_dir/work/04-combined_ranking_and_best_plots}"
outdir="${outdir:-$repo_dir/work/05-transferability_matrix}"
workers="${workers:-2}"
top_n="${top_n:-5}"
task="${task:-plan}"
builder="$repo_dir/scripts/hbond_transferability_matrix.py"
runner="$repo_dir/scripts/run_hbond_varpro_scan.sh"

mkdir -p "$outdir"
python3 "$builder" --rank-root "$rank_root" --outdir "$outdir" --runner "$runner" --top-n "$top_n" --workers "$workers"

case "$task" in
    plan) ;;
    run|all) "$outdir/run_matrix.sh" ;;
    *) printf 'ERROR: task must be plan, run, or all\n' >&2; exit 2 ;;
esac

if [ "$task" = run ] || [ "$task" = all ]; then
    python3 "$builder" --summarize --rank-root "$rank_root" --outdir "$outdir" --runner "$runner"
fi
