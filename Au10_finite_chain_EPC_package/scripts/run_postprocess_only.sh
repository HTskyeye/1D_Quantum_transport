#!/usr/bin/env bash
set -euo pipefail
mkdir -p logs
python scripts/01_extract_dvscf_grid.py | tee logs/01_extract_dvscf_grid.log
python scripts/02_compute_deformation_potential_wannier.py | tee logs/02_compute_deformation_potential_wannier.log
python scripts/03_extract_phonon_modes.py | tee logs/03_extract_phonon_modes.log
python scripts/04_compute_epc_matrix_wannier_ev.py | tee logs/04_compute_epc_matrix_wannier_ev.log
