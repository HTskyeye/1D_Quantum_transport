# Finite Au10 Chain Electron–Phonon Coupling Matrix Workflow

This repository contains the full workflow for a **finite 10-atom gold chain** calculation aimed at obtaining the **electron–phonon coupling (EPC) matrix in a Wannier basis**.

- **DFT / DFPT inputs** are prepared for Quantum ESPRESSO: geometry relaxation → SCF → NSCF → phonon/dvscf → dynmat.
- **Wannier projection** is prepared with Wannier90 / pw2wannier90, using Au `s/p/d` projections with SOC spinors.
- **Python post-processing** converts `dvscf`, phonon eigenvectors, and Wannier rotation matrices into the final EPC matrix.
- Final target outputs are `epc_matrix_wannier_eV.npy` and `epc_matrix_wannier_eV.txt`.

------

## 1. Workflow Overview (Brief)

The calculation follows the chain:

```text
QE relax / SCF / NSCF
        ↓
QE ph.x → dvscf and dynamical matrix
        ↓
dynmat.x → phonon frequencies and eigenvectors
        ↓
Wannier90 / pw2wannier90 → localized Wannier rotation matrices
        ↓
Python post-processing → EPC matrix in eV
```

**Physical target:**

The final matrix represents the phonon-mode-resolved coupling between Wannier orbitals,

```text
M_lambda(i,j) = sqrt(hbar / 2M omega_lambda) × <w_i | dV_lambda | w_j>
```

where `lambda` is the phonon mode index and `i,j` are Wannier orbital indices.

**System setting:**

- System: finite `Au10` chain.
- Cell: large-vacuum supercell, `14 × 14 × 42 Å`.
- DFT: PBE, smearing, noncollinear SOC enabled.
- K-point: Gamma only.
- Phonon modes: `3N = 30` modes for 10 Au atoms.
- Wannier space: Au `s/p/d` projections with spinors.

------

## 2. Environment

### 2.1 External codes

Required external programs:

- Quantum ESPRESSO: `pw.x`, `ph.x`, `dynmat.x`, `pw2wannier90.x`
- Wannier90: `wannier90.x`
- Python 3.9+

### 2.2 Python environment

A minimal conda setup is recommended:

```bash
conda create -n au10_epc python=3.10 "numpy<2" scipy -y
conda activate au10_epc
pip install -r requirements.txt
```

`numpy<2` is recommended because some scientific Python / compiled dependencies are still more stable with NumPy 1.x.

------

## 3. Repository Structure

```text
Au10_finite_chain_EPC_package/
  README.md
  requirements.txt
  FILE_NAME_MAPPING.csv
  CHECKSUMS_SHA256.txt

  inputs/
    qe/
      01_relax_geometry_Au10_finite_chain.in
      02_scf_ground_state_Au10_finite_chain.in
      03_nscf_wannier_wavefunctions_Au10.in
      04_phonon_gamma_dvscf_Au10.in
      05_dynmat_zero_dim_modes_Au10.in
      06_dynmat_crystal_asr_modes_Au10.in

    wannier/
      Au10_finite_chain_wannier.win
      pw2wannier90_Au10_finite_chain_wannier.in

  scripts/
    01_extract_dvscf_grid.py
    02_compute_deformation_potential_wannier.py
    03_extract_phonon_modes.py
    04_compute_epc_matrix_wannier_ev.py
    run_postprocess_only.sh
    run_full_workflow_template.sh

  pseudo/          # Put Au.upf here before running QE.
  tmp/             # QE temporary wavefunction / save folders.
  logs/            # Recommended output logs.
  outputs/         # Optional place to collect final results.
```

------

## 4. Input Files

### 4.1 Quantum ESPRESSO inputs

- `01_relax_geometry_Au10_finite_chain.in`  
  Geometry optimization of the finite Au10 chain.

- `02_scf_ground_state_Au10_finite_chain.in`  
  SCF calculation using the relaxed geometry.

- `03_nscf_wannier_wavefunctions_Au10.in`  
  NSCF calculation with a large number of empty bands for Wannier projection.  
  This step writes the wavefunction file used later by `02_compute_deformation_potential_wannier.py`.

- `04_phonon_gamma_dvscf_Au10.in`  
  Gamma-point phonon calculation.  
  This generates the dynamical matrix and the raw perturbation potential file `tmp/_ph0/Au_chain_10.dvscf1`.

- `05_dynmat_zero_dim_modes_Au10.in`  
  Dynmat post-processing using zero-dimensional ASR.

- `06_dynmat_crystal_asr_modes_Au10.in`  
  Alternative dynmat post-processing using crystal ASR.  
  This file writes `dynmat.eig`, which is read by `03_extract_phonon_modes.py`.

### 4.2 Wannier inputs

- `Au10_finite_chain_wannier.win`  
  Wannier90 input for Au `s/p/d` spinor projections.

- `pw2wannier90_Au10_finite_chain_wannier.in`  
  Interface input for `pw2wannier90.x`.  
  The readable Wannier seed is set to `Au10_finite_chain_wannier`.

------

## 5. Quick Start

### 5.1 Prepare pseudopotential

Place the Au pseudopotential in:

```text
pseudo/Au.upf
```

The QE input files assume:

```text
pseudo_dir = './pseudo/'
outdir     = './tmp/'
prefix     = 'Au_chain_10'
```

The QE prefix is intentionally kept as `Au_chain_10` because the generated QE save directory is expected at:

```text
tmp/Au_chain_10.save/
```

------

### 5.2 Step-by-step execution

Run all commands from the repository root.

#### (1) Geometry relaxation

```bash
mpirun -np 8 pw.x -in inputs/qe/01_relax_geometry_Au10_finite_chain.in > logs/01_relax.out
```

#### (2) SCF calculation

```bash
mpirun -np 8 pw.x -in inputs/qe/02_scf_ground_state_Au10_finite_chain.in > logs/02_scf.out
```

#### (3) NSCF calculation for Wannier projection

```bash
mpirun -np 8 pw.x -in inputs/qe/03_nscf_wannier_wavefunctions_Au10.in > logs/03_nscf.out
```

#### (4) Gamma-point phonon / dvscf calculation

```bash
mpirun -np 8 ph.x -in inputs/qe/04_phonon_gamma_dvscf_Au10.in > logs/04_phonon.out
```

#### (5) Dynmat post-processing

Use the crystal-ASR input if you want the file name expected by the Python extractor:

```bash
dynmat.x -in inputs/qe/06_dynmat_crystal_asr_modes_Au10.in > logs/05_dynmat.out
```

This should generate:

```text
dynmat.eig
```

#### (6) Wannier90 / pw2wannier90

Copy the renamed `.win` file to the project root and run Wannier90 with the same seed:

```bash
cp inputs/wannier/Au10_finite_chain_wannier.win ./Au10_finite_chain_wannier.win
wannier90.x -pp Au10_finite_chain_wannier > logs/06_wannier90_pp.out
mpirun -np 8 pw2wannier90.x -in inputs/wannier/pw2wannier90_Au10_finite_chain_wannier.in > logs/07_pw2wannier90.out
wannier90.x Au10_finite_chain_wannier > logs/08_wannier90.out
```

The post-processing script expects:

```text
Au10_finite_chain_wannier_u.mat
Au10_finite_chain_wannier_u_dis.mat   # optional, if disentanglement is used
```

------

### 5.3 Python post-processing only

After QE/PH/dynmat/Wannier90 have finished, run:

```bash
bash scripts/run_postprocess_only.sh
```

Equivalent transparent commands:

```bash
python scripts/01_extract_dvscf_grid.py
python scripts/02_compute_deformation_potential_wannier.py
python scripts/03_extract_phonon_modes.py
python scripts/04_compute_epc_matrix_wannier_ev.py
```

------

## 6. Python Post-processing Details

### 6.1 Extract `dvscf`

```bash
python scripts/01_extract_dvscf_grid.py
```

Input:

```text
tmp/_ph0/Au_chain_10.dvscf1
```

Output:

```text
dvscf_grid_Au10_gamma.npz
```

This script reshapes the QE perturbation potential into:

```text
(mode, nx, ny, nz) = (30, 144, 144, 432)
```

### 6.2 Build Cartesian deformation-potential matrix

```bash
python scripts/02_compute_deformation_potential_wannier.py
```

Main inputs:

```text
tmp/Au_chain_10.save/wfc1.dat
dvscf_grid_Au10_gamma.npz
Au10_finite_chain_wannier_u.mat
Au10_finite_chain_wannier_u_dis.mat   
```

Output:

```text
deformation_potential_cartesian_Ry_per_Bohr.npy
```

This file stores the Cartesian perturbation matrix before phonon-mode mass/frequency normalization.

### 6.3 Extract phonon frequencies and eigenvectors

```bash
python scripts/03_extract_phonon_modes.py
```

Input:

```text
dynmat.eig
```

Output:

```text
phonon_modes_Au10_gamma.npz
```

### 6.4 Assemble final EPC matrix

```bash
python scripts/04_compute_epc_matrix_wannier_ev.py
```

Inputs:

```text
deformation_potential_cartesian_Ry_per_Bohr.npy
phonon_modes_Au10_gamma.npz
```

Outputs:

```text
epc_matrix_wannier_eV.npy
epc_matrix_wannier_eV.txt
epc_calculation_summary.log
```

The `.npy` file is recommended for Python analysis.  
The `.txt` file is easier for manual inspection or cross-language use.

------

## 7. Output Files

The final important outputs are:

- `epc_matrix_wannier_eV.npy`  
  Final EPC matrix in eV. Shape: `(phonon_mode, wannier_i, wannier_j)`.

- `epc_matrix_wannier_eV.txt`  
  Text export with columns:

```text
mode  wann_i  wann_j  Re(M_eV)  Im(M_eV)
```

- `epc_calculation_summary.log`  
  Summary of phonon frequencies, prefactors, and mode status.

Intermediate outputs:

- `dvscf_grid_Au10_gamma.npz`
- `deformation_potential_cartesian_Ry_per_Bohr.npy`
- `phonon_modes_Au10_gamma.npz`

------

## 8. Notes and Common Pitfalls

1. **Keep the QE prefix unchanged.**  
   The input files still use `prefix = 'Au_chain_10'`; this is intentional because the Python scripts read QE files under `tmp/Au_chain_10.save/` and `tmp/_ph0/`.

2. **Wannier seed was renamed for readability.**  
   The Wannier seed is now `Au10_finite_chain_wannier`; therefore the expected files are `Au10_finite_chain_wannier_u.mat` and, when disentanglement is active, `Au10_finite_chain_wannier_u_dis.mat`.

3. **Memory usage can be high.**  
   The `dvscf` extraction reads a large complex grid and the Wannier-grid reconstruction can require several GB of memory. Use a machine with sufficient RAM.


------

## 9. File Renaming Record

A full mapping from original uploaded names to the renamed package paths is provided in:

```text
FILE_NAME_MAPPING.csv
```

------

## 10. License
