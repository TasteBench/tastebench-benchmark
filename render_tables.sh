#!/usr/bin/env bash
# Re-render every reference table and figure from the artifacts shipped in
# this directory: committed OOF prediction CSVs, parquet predictions,
# GNN grid outputs, and human-baseline analysis. No external data is
# downloaded; no models are trained.
#
# Inputs:
#   food_similarity/results/oof_predictions/
#   molecular/results/grid/, molecular/results/fart_augmented_test/
#   human_baseline/results/
#
# Runtime is dominated by BCa bootstrap (n=10,000 resamples). The
# slowest single render is render_table_ablation_features.py, which
# sweeps CIs over 105 (model, feature-subset) pairs.
#
# Each area has its own verify.sh; this top-level script chains them.
#
# Usage:  bash render_tables.sh
#         bash render_tables.sh --check-diff   # also git-diff outputs

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")" && pwd)"

CHECK_DIFF=0
[[ "${1:-}" == "--check-diff" ]] && CHECK_DIFF=1

echo "========================================================"
echo "  TasteBench reference-results render"
echo "  Re-rendering all tables from committed OOFs."
echo "  No downloads, no training."
echo "========================================================"

bash "${REPO_ROOT}/food_similarity/verify.sh"
bash "${REPO_ROOT}/molecular/verify.sh"
bash "${REPO_ROOT}/human_baseline/verify.sh"

echo ""
echo "[$(date +%H:%M:%S)] All renders complete."
echo ""
echo "Outputs:"
echo "  ${REPO_ROOT}/rendered_tables/human_baseline/{human_baseline_table.tex, group_size_curve.pdf}"
echo "  ${REPO_ROOT}/rendered_tables/model_results_tables/*.tex"
echo "  ${REPO_ROOT}/rendered_tables/molecular_prediction/*.tex"

if [[ "${CHECK_DIFF}" == "1" ]]; then
  echo ""
  echo "[$(date +%H:%M:%S)] Diffing against committed outputs..."
  if git -C "${REPO_ROOT}" diff --stat -- rendered_tables/ | grep -q .; then
    echo "Some outputs differ from committed copies; see git diff for details."
    exit 1
  else
    echo "All rendered outputs are byte-identical to the committed copies."
  fi
fi

echo ""
echo "Done."
