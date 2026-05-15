"""
=============================================================================
Figure 4 - Plasmon-coupled photon emission spectrum from an MIM tunnel
            junction (10Au-vacuum-10Au, 360 spinor degrees of freedom,
            with SOC and first-order Born e-ph self-energy).

            For each bias V the script computes the current-current noise
            spectrum at photon energy hbar*w
                S_jj(hbar*w) = sum_E Tr[ M G^<(E) M^dagger G^>(E - hbar*w) ] dE
            and the observable emission spectrum
                Spectrum(hbar*w) = S_jj(hbar*w) * LDOS(hbar*w) * eta_rad(hbar*w)
            where M is the vacuum (tip-to-tip) coupling, G^</> are the
            full lesser/greater Green's functions including e-ph self-energy
            (decoherence built in), and LDOS(hbar*w), eta_rad(hbar*w) come
            from a separate FDTD simulation of the silver-nanocube plasmon.

            The NEGF backbone (lead-cell self-energy cache, G^0 batch solve,
            e-ph self-energy, full G with e-ph) is reused from
            figure4_intrinsic_efficiency.py via importlib.

Required input files:
    Au_chain_10_hr.dat         Wannier90 hr.dat for the 10-atom Au chain
                               (180 spinor orbitals, includes SOC).
    EPC_Matrix_Final_eV.npy    Mode-resolved e-ph coupling matrices,
                               shape (30, 180, 180), units eV.
    nanocube_LDOS_RE_data.csv  Silver-nanocube plasmon LDOS(lambda) and
                               radiation efficiency(lambda) from a separate
                               FDTD simulation. Wavelength column either
                               'Wavelength' (nm) or 'Mylamb (m)' (m); the
                               LDOS / radiation-efficiency columns are
                               matched by case-insensitive substring.

Usage:
    python figure4_emission_spectrum.py

Output:
    figure4_emission_spectrum_data.npz
        photon energies, V grid, normalised LDOS, radiation efficiency,
        S_jj(hbar*w, V), Spectrum(hbar*w, V).
=============================================================================
"""

import os
os.environ["MKL_NUM_THREADS"]      = "1"
os.environ["OMP_NUM_THREADS"]      = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd
import torch
from scipy.interpolate import interp1d


# Reuse the NEGF backbone from the intrinsic-efficiency script (same dir).
import importlib.util as _ilu
_HERE = os.path.dirname(os.path.abspath(__file__))
_spec = _ilu.spec_from_file_location(
    "intrinsic_efficiency",
    os.path.join(_HERE, "Intrinsic_efficiency_MIM.py"),
)
_main = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_main)

NEGFSolverGPU      = _main.NEGFSolverGPU
build_static_data  = _main.build_static_data


# ==========================================================================
# Plasmon LDOS and radiation efficiency from CSV (auto-detect columns)
# ==========================================================================
def load_plasmon_data(path):
    """Return interpolators (interp_ldos, interp_radeff) on photon energy in eV."""
    df = pd.read_csv(path)

    if 'Wavelength' in df.columns:
        df['Energy_eV'] = 1239.84193 / df['Wavelength']
    elif 'Mylamb (m)' in df.columns:
        df['Energy_eV'] = 1239.84193 / (df['Mylamb (m)'] * 1e9)
    else:
        raise ValueError(f"Unrecognised wavelength column. Columns: {list(df.columns)}")

    ldos_col = next((c for c in df.columns if 'LDOS' in c.upper()), None)
    re_col   = next((c for c in df.columns
                     if 'RAD' in c.upper() and 'EFF' in c.upper()), None)
    if ldos_col is None or re_col is None:
        raise ValueError(
            f"LDOS or radiation-efficiency column not found. Columns: {list(df.columns)}"
        )

    df = df.dropna(subset=[ldos_col, re_col, 'Energy_eV']).sort_values('Energy_eV')

    ldos_norm = (df[ldos_col] / df[ldos_col].max()).values
    radeff    = df[re_col].values
    E_eV      = df['Energy_eV'].values

    interp_ldos   = interp1d(E_eV, ldos_norm, kind='linear',
                             bounds_error=False, fill_value=0.0)
    interp_radeff = interp1d(E_eV, radeff,    kind='linear',
                             bounds_error=False, fill_value=0.0)
    return interp_ldos, interp_radeff


# ==========================================================================
# Spectrum solver: extends NEGFSolverGPU with photon-energy machinery
# ==========================================================================
class SpectrumSolverGPU(NEGFSolverGPU):
    def __init__(self, static, V_list, E_grid, photon_energies,
                 interp_ldos_func, interp_radeff_func):
        super().__init__(
            static['H_wire_base'],
            static['M_eph_array'], static['omegas'], static['n_bose'],
            static['lead_L'], static['lead_R'],
            static['t_map_spinor'], static['T_vac_spinor'],
            V_list, E_grid,
        )
        self.V_list = V_list
        self.photon_energies = np.asarray(photon_energies, dtype=float)
        self.N_hw = len(self.photon_energies)

        # photon-energy index shifts on the energy grid
        self.photon_shifts = [int(round(hw / self.dE)) for hw in self.photon_energies]

        ldos_vals   = np.asarray(interp_ldos_func(self.photon_energies),   dtype=float)
        radeff_vals = np.asarray(interp_radeff_func(self.photon_energies), dtype=float)
        self.ldos_arr   = torch.tensor(ldos_vals,   dtype=self.rdtype, device=self.device)
        self.radeff_arr = torch.tensor(radeff_vals, dtype=self.rdtype, device=self.device)

    def compute_full_GlGg_with_eph(self, voltage):
        """Convenience: only the lesser/greater functions are needed for S_jj."""
        Gr_full, Gl_full, Gg_full, _, _ = self.compute_full_G_with_eph(voltage)
        del Gr_full
        if self.device.type == 'cuda':
            torch.cuda.empty_cache()
        return Gl_full, Gg_full

    def compute_noise_spectrum(self, Gl, Gg):
        """
        S_jj(hbar*w) = sum_E Tr[ M G^<(E) M^dagger G^>(E - hbar*w) ] dE.

        Pre-compute X(E) = M G^<(E) M^dagger once, then loop over photon
        energies with cheap energy-axis shifts of G^>.
        """
        M     = self.M_matrix
        M_dag = M.conj().T

        X = torch.einsum('ij, kjl, lm -> kim', M, Gl, M_dag)        # (NE, N, N)

        S_jj_list = []
        for shift in self.photon_shifts:
            # G^>(E - hbar*w)[k] = Gg[k - shift] -> _shift_E(Gg, -shift)
            Gg_shift = self._shift_E(Gg, -shift)
            term = torch.einsum('kij, kji -> k', X, Gg_shift).real
            S_jj_list.append((term.sum() * self.dE).item())
            del Gg_shift

        del X
        return np.array(S_jj_list)

    def scan_voltages(self):
        ldos_np   = self.ldos_arr.cpu().numpy()
        radeff_np = self.radeff_arr.cpu().numpy()

        out = {
            'photon_energies_eV':   self.photon_energies,
            'V_list':               np.asarray(self.V_list),
            'LDOS_norm':            ldos_np,
            'radiation_efficiency': radeff_np,
            'S_jj':                 np.zeros((len(self.V_list), self.N_hw)),
            'Spectrum':             np.zeros((len(self.V_list), self.N_hw)),
        }

        for iv, V in enumerate(self.V_list):
            Gl_full, Gg_full = self.compute_full_GlGg_with_eph(float(V))
            S_jj = self.compute_noise_spectrum(Gl_full, Gg_full)
            del Gl_full, Gg_full

            spectrum = S_jj * ldos_np * radeff_np
            out['S_jj'][iv]     = S_jj
            out['Spectrum'][iv] = spectrum

            if self.device.type == 'cuda':
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()

        return out


# ==========================================================================
# Entry point
# ==========================================================================
def main():
    static = build_static_data('Au_chain_10_hr.dat', 'EPC_Matrix_Final_eV.npy')
    interp_ldos, interp_radeff = load_plasmon_data('nanocube_LDOS_RE_data.csv')

    V_list          = [0.5, 1.0, 1.7]
    energies        = np.linspace(-4.0, 4.0, 500)
    photon_energies = np.linspace(0.5, 3.0, 150)

    solver = SpectrumSolverGPU(
        static, V_list, energies, photon_energies,
        interp_ldos, interp_radeff,
    )

    res = solver.scan_voltages()

    np.savez(
        'figure4_emission_spectrum_data.npz',
        photon_energies_eV    = res['photon_energies_eV'],
        V_list                = res['V_list'],
        LDOS_norm             = res['LDOS_norm'],
        radiation_efficiency  = res['radiation_efficiency'],
        S_jj                  = res['S_jj'],
        Spectrum              = res['Spectrum'],
    )


if __name__ == '__main__':
    main()