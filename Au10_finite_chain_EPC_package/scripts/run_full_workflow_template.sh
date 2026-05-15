#!/usr/bin/env bash
set -euo pipefail

NPROC=${NPROC:-8}
QE_BIN=${QE_BIN:-pw.x}
PH_BIN=${PH_BIN:-ph.x}
DYNMAT_BIN=${DYNMAT_BIN:-dynmat.x}
PW2WAN_BIN=${PW2WAN_BIN:-pw2wannier90.x}
WANNIER_BIN=${WANNIER_BIN:-wannier90.x}

mkdir -p outputs logs tmp pseudo

echo "[1/8] QE relaxation"
mpirun -np "$NPROC" "$QE_BIN" -in inputs/qe/01_relax_geometry_Au10_finite_chain.in > logs/01_relax.out

echo "[2/8] QE SCF"
mpirun -np "$NPROC" "$QE_BIN" -in inputs/qe/02_scf_ground_state_Au10_finite_chain.in > logs/02_scf.out

echo "[3/8] QE NSCF for Wannier wavefunctions"
mpirun -np "$NPROC" "$QE_BIN" -in inputs/qe/03_nscf_wannier_wavefunctions_Au10.in > logs/03_nscf.out

echo "[4/8] PH Gamma dvscf"
mpirun -np "$NPROC" "$PH_BIN" -in inputs/qe/04_phonon_gamma_dvscf_Au10.in > logs/04_phonon.out

echo "[5/8] dynmat phonon modes"
"$DYNMAT_BIN" -in inputs/qe/06_dynmat_crystal_asr_modes_Au10.in > logs/05_dynmat.out

echo "[6/8] Wannier90 preprocessing and pw2wannier90 interface"
cp inputs/wannier/Au10_finite_chain_wannier.win ./Au10_finite_chain_wannier.win
"$WANNIER_BIN" -pp Au10_finite_chain_wannier > logs/06_wannier90_pp.out
mpirun -np "$NPROC" "$PW2WAN_BIN" -in inputs/wannier/pw2wannier90_Au10_finite_chain_wannier.in > logs/07_pw2wannier90.out
"$WANNIER_BIN" Au10_finite_chain_wannier > logs/08_wannier90.out

echo "[7/8] Python post-processing: dvscf / deformation potential / phonon modes"
python scripts/01_extract_dvscf_grid.py | tee logs/09_extract_dvscf.log
python scripts/02_compute_deformation_potential_wannier.py | tee logs/10_deformation_potential.log
python scripts/03_extract_phonon_modes.py | tee logs/11_extract_phonon_modes.log

echo "[8/8] Assemble final EPC matrix"
python scripts/04_compute_epc_matrix_wannier_ev.py | tee logs/12_epc_final.log

echo "Done. Main outputs: epc_matrix_wannier_eV.npy, epc_matrix_wannier_eV.txt, epc_calculation_summary.log"
