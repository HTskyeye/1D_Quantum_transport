# Sub-Poissonian single-photon emission from 1D Au atomic chains

This repository contains the source code that reproduces the figures of

> *Sub-Poissonian single-photon emission driven by resonant inelastic electron
> tunneling in one-dimensional gold atomic chains*

The scripts implement a non-equilibrium Green's function (NEGF) framework on top of a tight-binding Hamiltonian parameterized by DFT+MLWF. They cover four numerical tasks that, together, build the picture summarised in the paper: a pristine elastic I–V scan of the Au-vacuum-Au junction, a bias scan of the Fano factor with and without first-order Born electron-phonon (e-ph) self-energy, an SVD-based decomposition of the transmission t-matrix into its s/p/d orbital components, the intrinsic inelastic/elastic branching ratio at a fixed plasmon energy, and the plasmon-coupled emission spectrum that combines the current-current noise with an FDTD-derived LDOS and radiation efficiency.

## Repository layout

| Script | Figure in the paper | What it computes |
|---|---|---|
| `Coherent_transport.py` | Fig. 1c, Fig. 2b | Elastic I(V) of the 10Au-vacuum-10Au junction (no e-ph). NumPy/SciPy + Kwant, parallelised over bias with joblib. |
| `Fano_factor_chain.py` | Fig. 3a | Fano factor F(V) of an isolated 10-atom chain (no vacuum gap) for Au (with SOC) or C (no SOC), with optional first-order Born e-ph self-energy. |
| `Channel_decomposition.py` | Fig. 3b–d | At V*, the Fano-factor minimum, builds the Fisher–Lee t-matrix, SVD-decomposes it into channels, propagates each incoming mode through the chain and reports s/p/d weights. Imports the chain machinery from `Fano_factor_chain.py`. |
| `Fano_factor_MIM.py` | Fig. 5b–c | Fano factor F(V) of the full MIM junction (two 10-atom chains + vacuum gap, 360 spinor DOFs) in both elastic and with-e-ph regimes. PyTorch on GPU, FP64. |
| `Intrinsic_efficiency_MIM.py` | Fig. 4e–f | Inelastic / elastic current ratio at fixed plasmon energy, both with and without e-ph self-energy. Exposes the GPU NEGF backbone (`NEGFSolverGPU`) for reuse. |
| `emission_spectrum_MIM.py` | Fig. 4b–c | Current–current noise spectrum S_jj(ℏω, V) and emission spectrum S_jj·LDOS·η_rad combining the NEGF backbone with FDTD-derived plasmon data. Imports from `Intrinsic_efficiency_MIM.py`. |

All scripts share the same physical conventions:

- Energies in eV, bias in V (so eV = energy in eV).
- 9-orbital (s + 3p + 5d) Slater–Koster basis for bulk Au and the 1D chain.
- Spin–orbit coupling included via spinor expansion `M_spinor = I_2 ⊗ M_orb` for the Au case (180 spinor orbitals per 10-atom wire).
- Lead self-energies built recursively with Kwant on a Au FCC unit cell and projected onto the contact-atom block via a fixed Slater–Koster bridge T_map (3 nearest-neighbour bulk atoms → 1 chain end atom).
- e-ph coupling treated to first-order Born; the polaron shift is **not** included. Acoustic translations (modes 0–2) have ~0 EPC norm and are skipped.

## Required data files

Place the following files in the working directory before running:

- `Au_chain_10_hr.dat` — Wannier90 `*_hr.dat` for the isolated 10-atom Au chain, 180 spinor orbitals (includes SOC). Built from a Wien2k+Wannier90 workflow as described in *Methods*.
- `EPC_Matrix_Final_eV.npy` — mode-resolved e-ph coupling tensor of shape `(30, 180, 180)` in eV, computed from a Wien2k+wannierEPW phonon calculation at Γ. Required by `Fano_factor_chain.py --eph`, `Fano_factor_MIM.py`, `Intrinsic_efficiency_MIM.py`, and `emission_spectrum_MIM.py`.
- `90_carbonmatrix.csv` — 90×90 (no spin) tight-binding Hamiltonian of the carbon-doped 10-atom chain. Required only by `Fano_factor_chain.py --center 90_carbonmatrix.csv` for the green curve in Fig. 3a.
- `nanocube_LDOS_RE_data.csv` — silver-nanocube plasmon data from a separate COMSOL FEM simulation. Required by `emission_spectrum_MIM.py`. The wavelength column may be `Wavelength` (nm) or `Mylamb (m)` (m); the LDOS / radiation-efficiency columns are matched by case-insensitive substrings (`LDOS`, `RAD…EFF`).

These input files can be regenerated from scratch with Wien2k + Wannier90 + COMSOL following the *Methods* section. Pre-computed copies are available from the corresponding author on reasonable request.

## Software requirements

- Python ≥ 3.9
- NumPy, SciPy, pandas
- [kwant](https://kwant-project.org/) ≥ 1.4 (semi-infinite lead self-energy)
- [PyTorch](https://pytorch.org/) ≥ 1.13 (used by the MIM scripts; CUDA strongly recommended for `Fano_factor_MIM.py` and `emission_spectrum_MIM.py`)
- joblib (used by `Coherent_transport.py` for the bias scan)

A minimal `requirements.txt`:

```
numpy>=1.22
scipy>=1.9
pandas>=1.5
joblib>=1.2
kwant>=1.4
torch>=1.13
```

The `MKL_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1` environment variables are set at the top of every script to avoid oversubscription when bias points are parallelised externally; remove them if you want library-level threading.

## Reproducing the figures

The four numerical experiments below correspond one-to-one to Figs. 1–5 of the manuscript. All scripts write a `*.npz` archive in the working directory; plotting is done separately and is not included here.

**Figure 1 — Elastic I–V of the MIM junction**

```bash
python Coherent_transport.py
# -> figure1_iv_data.npz: V grid, I_elastic
```

**Figure 3a — Fano factor of the isolated 10-atom chain**

Three configurations are compared:

```bash
# Pristine Au, purely elastic (orange curve in Fig. 3a)
python Fano_factor_chain.py --center Au_chain_10_hr.dat
# -> figure3_chain_data.npz

# Pristine Au with first-order Born e-ph (blue curve)
python Fano_factor_chain.py --center Au_chain_10_hr.dat --eph

# Carbon-doped chain with e-ph (green curve)
python Fano_factor_chain.py --center 90_carbonmatrix.csv --eph
```

**Figure 3b–d — Channel and orbital decomposition at V***

```bash
# Pristine Au, elastic
python Channel_decomposition.py --center Au_chain_10_hr.dat
# -> figure3_channels_data.npz

# Pristine Au with e-ph
python Channel_decomposition.py --center Au_chain_10_hr.dat --eph

# Carbon-doped chain with e-ph
python Channel_decomposition.py --center 90_carbonmatrix.csv --eph
```

If `figure3_chain_data.npz` from the previous step is in the working directory, V* is read from it; otherwise it is found on the fly by a quick bias scan.

**Figure 4 — Intrinsic inelastic efficiency and emission spectrum (MIM)**

```bash
python Intrinsic_efficiency_MIM.py
# -> figure4_intrinsic_efficiency_data.npz

python emission_spectrum_MIM.py
# -> figure4_emission_spectrum_data.npz
```

**Figure 5 — MIM Fano factor**

```bash
python Fano_factor_MIM.py
# -> figure5_MIM_fano_data.npz
```

The two MIM Fano-factor scripts are GPU-resident; on CPU they run but are slow.

## Output schema

Every `*.npz` archive uses self-describing keys. The most important ones:

- `V_bias_V` — bias grid in volts.
- `I_elastic` / `I_arb` — current in A (Fig. 1) or arbitrary units consistent with the Fano integrand (Fig. 3, Fig. 5).
- `Fano_factor`, `Fano_elastic`, `Fano_with_eph` — F(V).
- `taus`, `top1_*`, `weighted_*` — channel decomposition output (Fig. 3).
- `J_el_*`, `J_inel_*`, `ratio_*`, `eta_*` — branching-ratio output (Fig. 4).
- `S_jj`, `Spectrum`, `LDOS_norm`, `radiation_efficiency` — emission-spectrum output (Fig. 4).

## Notes on the physical model

- **Lead self-energy.** Computed recursively from a 3×3-cross-section Au FCC unit cell with the Slater–Koster parameters tabulated in `_params_ry` (Ry → eV via `RY_TO_EV = 13.6056980659`). The resulting 81×81 (no spin) self-energy is mapped onto the 9-orbital contact atom by a fixed projection `t_map_orbital` and then promoted to spinor space.
- **Vacuum coupling.** The tip-to-tip hopping in the MIM is a diagonal `T_vac = -0.08 eV · I_9` (`-0.10 eV · I_9` in `Coherent_transport.py`); this single number sets the gap conductance and is the main fitting handle. Everything else (band structure, SOC, e-ph) is parameter-free at the chain level.
- **Wide-band-limit (WBL) toggle.** The full-Σ versus WBL comparison shown in Fig. 1c is performed inside `Coherent_transport.py` by replacing the Kwant `lead.selfenergy(E)` call with a constant imaginary matrix; the published version uses the full energy-dependent Σ.
- **Temperature.** Each script sets its own `kT`; default values reflect the cryogenic conditions discussed in the *Discussion*. They can be tuned at the top of each file (`KT`, `KT_ELEC`, `KT_PHON`, `T_KT`).

## Citation

If you use this code, please cite:

> [Authors], *Sub-Poissonian single-photon emission driven by resonant inelastic electron tunneling in one-dimensional gold atomic chains*, [Journal] (2026).

## Contact

Questions and issues are best raised through the journal's data-availability channel; for direct contact, see the corresponding author of the paper.
