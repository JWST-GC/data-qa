#!/bin/bash
#SBATCH --account=astronomy-dept
#SBATCH --qos=astronomy-dept-b          # burst; astronomy-dept / adamginsburg priority QOS forbidden
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=2
#SBATCH --mem=8gb                     # o078 F212N+F480M peaked at 0.7 GB (sacct 49352655)
#SBATCH --time=02:00:00
#SBATCH --output=/orange/adamginsburg/jwst/logs/peppar_combine_%x_%j.out
# Combined (reprojected, averaged) peppar FINAL residuals for ONE observation, every filter that has
# per-frame residuals (combine_peppar_residuals.py has the method).  Diagnostic product.
#
#   sbatch --job-name=jwst-gc-treasury-10678-peppar-combine-o078 \
#          --export=ALL,PROGRAM=10678,OBS=078 combine_peppar_residuals.sbatch
#
# Env: PROGRAM, OBS (required); FILTERS (optional, space separated); OVERWRITE=1 to rebuild;
#      RESTORE_SKY=1 adds peppar's own sky back (--restore-sky); PEPPAR_VERSION=v3 reads <field>/peppar_v3;
#      PEPPAR_VERSION=nanfix PEPPAR_ROOT=<dir> reads a rerun under <dir>/o<obs>/<FILT>/.
#      DATA_QA_REPO = data-qa checkout holding this script (sbatch runs a spooled copy of this file,
#      so the script cannot be found relative to it).
set -euo pipefail

: "${PROGRAM:?set PROGRAM}" "${OBS:?set OBS}"
DATA_QA_REPO="${DATA_QA_REPO:?set DATA_QA_REPO to the data-qa checkout}"
export DATA_QA_REPO
PY="${PY:-/blue/adamginsburg/adamginsburg/miniconda3/envs/python313/bin/python3}"
args=(--program "${PROGRAM}" --obs "${OBS}")
[ -n "${FILTERS:-}" ] && args+=(--filters ${FILTERS})
[ "${OVERWRITE:-0}" = "1" ] && args+=(--overwrite)
[ "${RESTORE_SKY:-0}" = "1" ] && args+=(--restore-sky)
[ -n "${PEPPAR_VERSION:-}" ] && args+=(--peppar-version "${PEPPAR_VERSION}")
[ -n "${PEPPAR_ROOT:-}" ] && args+=(--peppar-root "${PEPPAR_ROOT}")
echo "peppar-combine: program=${PROGRAM} obs=${OBS} filters=${FILTERS:-all} overwrite=${OVERWRITE:-0}"
"${PY}" -I "${DATA_QA_REPO}/scripts/peppar/combine_peppar_residuals.py" "${args[@]}"
