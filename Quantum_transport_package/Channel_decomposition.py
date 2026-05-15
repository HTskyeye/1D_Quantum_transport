"""
=============================================================================
Figure 3 - Channel decomposition along the 10-atom chain.
            At the optimal bias V* (Fano-factor minimum) the script:
              1. scans T(E) inside the bias window [-V*/2, +V*/2] and locates
                 the strongest resonance E*;
              2. builds the Fisher-Lee t-matrix
                 t = i sqrt(Gamma_L) G^r sqrt(Gamma_R) on the contact-atom block;
              3. SVD-decomposes t to obtain transmission eigenvalues tau_i
                 and incoming-channel modes v_in;
              4. propagates each v_in through the scattering region as
                 |Psi> = G^r sqrt(Gamma_R) |v_in> and computes spin-summed
                 s/p/d orbital weights P_l on the full chain;
              5. reports both the top-1 channel and a tau-weighted average
                 over all open channels (tau_i > tau_threshold).

            Works for both Au (with SOC, 180-orbital) and C (no SOC,
            90-orbital) center regions, with optional first-order Born e-ph
            self-energy.

Required input files:
    Au_chain_10_hr.dat        Wannier90 hr.dat for the 10-atom Au chain
                              (180 spinor orbitals, includes SOC).
                                              -- OR --
    90_carbonmatrix.csv       90 x 90 (no spin) Hamiltonian of the 10-atom
                              carbon chain.

    EPC_Matrix_Final_eV.npy   Required only when --eph is set.

    figure3_chain_data.npz    Optional. Output of figure3_chain_iv_fano.py
                              with V_bias_V, Fano_factor. If present, V* is
                              read from it; otherwise V* is found by an
                              on-the-fly bias scan.

Usage:
    python figure3_channel_decomposition.py --center Au_chain_10_hr.dat
    python figure3_channel_decomposition.py --center 90_carbonmatrix.csv --eph

Output:
    figure3_channels_data.npz   tau_i, top-1 / weighted s/p/d weights,
                                T(E) scan in the bias window, V*, E*, F_min.
=============================================================================
"""

import argparse
import os
os.environ["MKL_NUM_THREADS"]      = "1"
os.environ["OMP_NUM_THREADS"]      = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np

# Reuse the shared transport machinery (same directory).
import importlib.util as _ilu
_HERE = os.path.dirname(os.path.abspath(__file__))
_spec = _ilu.spec_from_file_location(
    "chain_iv_fano",
    os.path.join(_HERE, "Fano_factor_chain.py"),
)
_main = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_main)

TransportSetup                = _main.TransportSetup
precompute_G0_lesser_greater  = _main.precompute_G0_lesser_greater
build_eph_self_energy         = _main.build_eph_self_energy
calculate_transport           = _main.calculate_transport
ETA                           = _main.ETA
N_ATOMS                       = _main.N_ATOMS


# ==========================================================================
# Orbital-index tables on the full chain.
# Spinor convention (with SOC): each atom holds 18 indices laid out as
#   [s_up, p_x_up, p_y_up, p_z_up, d_xy_up, d_yz_up, d_zx_up, d_x2-y2_up, d_z2_up,
#    s_dn, p_x_dn, ...]
# (spin-major from expand_to_spinor: I_2 (x) M_orb).
# Non-SOC convention: each atom holds 9 indices [s, p_x, p_y, p_z, d_xy, ...].
# ==========================================================================
_LOCAL_PER_SPIN = {'s': [0], 'p': [1, 2, 3], 'd': [4, 5, 6, 7, 8]}


def make_orbital_index(with_soc):
    """Return {'s': [...], 'p': [...], 'd': [...]} with full-chain indices,
    summed over spin when SOC is present."""
    orb_idx = {}
    if with_soc:
        for ell, local in _LOCAL_PER_SPIN.items():
            full = []
            for i in range(N_ATOMS):
                for sigma in (0, 1):
                    spin_offset = sigma * 9
                    for a in local:
                        full.append(i * 18 + spin_offset + a)
            orb_idx[ell] = np.array(full, dtype=int)
    else:
        for ell, local in _LOCAL_PER_SPIN.items():
            full = []
            for i in range(N_ATOMS):
                for a in local:
                    full.append(i * 9 + a)
            orb_idx[ell] = np.array(full, dtype=int)
    return orb_idx


# ==========================================================================
# Fisher-Lee t-matrix, SVD, channel propagation, orbital projection
# ==========================================================================
def hermitian_sqrt(M):
    """Numerically stable square root of a Hermitian positive-semidefinite
    matrix (clip negative eigenvalues from numerical noise)."""
    Mh = 0.5 * (M + M.conj().T)
    w, V = np.linalg.eigh(Mh)
    w = np.clip(w, 0.0, None)
    return V @ np.diag(np.sqrt(w)) @ V.conj().T


def build_t_matrix(Gr, Gam_L, Gam_R, idx_L, idx_R):
    """t = i sqrt(Gamma_L) G^r_LR sqrt(Gamma_R) on the contact-atom block."""
    GL_blk = Gam_L[idx_L, idx_L]
    GR_blk = Gam_R[idx_R, idx_R]
    sqrtGL = hermitian_sqrt(GL_blk)
    sqrtGR = hermitian_sqrt(GR_blk)
    Gr_LR  = Gr[idx_L, :][:, idx_R]
    t      = 1j * sqrtGL @ Gr_LR @ sqrtGR
    return t, sqrtGL, sqrtGR


def channel_decomposition(t):
    """SVD: t = U Sigma V^dagger. Returns (taus, u_out, v_in) with
    tau_i = Sigma_ii^2 and v_in = V (right-contact incoming modes)."""
    U, S, Vh = np.linalg.svd(t)
    return S**2, U, Vh.conj().T


def propagate_channel(v_in, Gr, sqrtGR, idx_R):
    """|Psi> = G^r sqrt(Gamma_R) |v_in> in the full scattering region."""
    source = np.zeros(Gr.shape[0], dtype=complex)
    source[idx_R] = sqrtGR @ v_in
    return Gr @ source


def project_orbital_weights(Psi, orb_idx):
    """Spin-summed s/p/d weights on the full chain: P_l = sum |Psi|^2 / total."""
    density = np.abs(Psi)**2
    total = density.sum()
    if total < 1e-20:
        return {'s': 0.0, 'p': 0.0, 'd': 0.0}
    w = {ell: float(density[idx].sum() / total) for ell, idx in orb_idx.items()}
    s = sum(w.values())
    if s > 1e-12:
        for k in w:
            w[k] /= s
    return w


def channel_orbital_analysis(t, Gr, sqrtGR, idx_R, orb_idx, tau_threshold=0.05):
    """Top-1 and tau-weighted s/p/d distributions over open channels."""
    taus, _, v_in = channel_decomposition(t)

    Psi_top1 = propagate_channel(v_in[:, 0], Gr, sqrtGR, idx_R)
    top1 = project_orbital_weights(Psi_top1, orb_idx)
    top1['tau'] = float(taus[0])

    sel = taus > tau_threshold
    if not np.any(sel):
        sel = np.zeros_like(taus, dtype=bool); sel[0] = True
    sum_tau = float(taus[sel].sum())

    weighted = {'s': 0.0, 'p': 0.0, 'd': 0.0}
    for i in np.where(sel)[0]:
        Psi_i = propagate_channel(v_in[:, i], Gr, sqrtGR, idx_R)
        w_i   = project_orbital_weights(Psi_i, orb_idx)
        for k in weighted:
            weighted[k] += float(taus[i]) * w_i[k]
    if sum_tau > 1e-12:
        for k in weighted:
            weighted[k] /= sum_tau
    weighted['sum_tau'] = sum_tau

    return {
        'taus':          taus,
        'top1':          top1,
        'weighted':      weighted,
        'channels_kept': int(sel.sum()),
    }


# ==========================================================================
# At a given bias V, scan T(E) inside [-V/2, V/2], locate E*, build t-matrix.
# ==========================================================================
def compute_t_at_voltage(setup, voltage, energies, with_eph, n_E_window=41):
    if with_eph:
        G0_dict = precompute_G0_lesser_greater(setup, voltage, energies)
        Sig_ph_full, _, _ = build_eph_self_energy(setup, G0_dict, energies)
        E_grid_full = np.array(energies)

        def get_Sigph_r(E):
            if E < E_grid_full[0] or E > E_grid_full[-1]:
                return np.zeros((setup.dim_wire, setup.dim_wire), dtype=complex)
            idx = int(np.argmin(np.abs(E_grid_full - E)))
            return Sig_ph_full[idx]
    else:
        def get_Sigph_r(E):
            return np.zeros((setup.dim_wire, setup.dim_wire), dtype=complex)

    H_sys = setup.build_H_system_linear_drop(voltage)
    eyeN  = np.eye(setup.dim_wire, dtype=complex)
    idx_L = slice(0, setup.n_orb)
    idx_R = slice(setup.dim_wire - setup.n_orb, setup.dim_wire)

    # T(E) scan inside the bias window
    E_window = np.linspace(-voltage/2.0, +voltage/2.0, n_E_window)
    T_scan   = np.zeros(n_E_window)
    for k, E in enumerate(E_window):
        Sigma_L, Sigma_R = setup.calculate_lead_self_energies(E, voltage)
        Gam_L = 1j * (Sigma_L - Sigma_L.conj().T)
        Gam_R = 1j * (Sigma_R - Sigma_R.conj().T)
        Gr_k = np.linalg.solve(
            (E + 1j*ETA) * eyeN - H_sys - Sigma_L - Sigma_R - get_Sigph_r(E),
            eyeN
        )
        Ga_k = Gr_k.conj().T
        T_scan[k] = float(np.real(np.trace(Gam_L @ Gr_k @ Gam_R @ Ga_k)))

    idx_star = int(np.argmax(T_scan))
    E_star   = float(E_window[idx_star])

    # Full t-matrix at E*
    Sigma_L, Sigma_R = setup.calculate_lead_self_energies(E_star, voltage)
    Gam_L = 1j * (Sigma_L - Sigma_L.conj().T)
    Gam_R = 1j * (Sigma_R - Sigma_R.conj().T)
    Gr = np.linalg.solve(
        (E_star + 1j*ETA) * eyeN - H_sys - Sigma_L - Sigma_R - get_Sigph_r(E_star),
        eyeN
    )
    t, sqrtGL, sqrtGR = build_t_matrix(Gr, Gam_L, Gam_R, idx_L, idx_R)

    Ga = Gr.conj().T
    T_caroli = float(np.real(np.trace(Gam_L @ Gr @ Gam_R @ Ga)))
    T_svd    = float(np.real(np.trace(t.conj().T @ t)))

    return {
        't': t, 'Gr': Gr, 'sqrtGR': sqrtGR, 'idx_R': idx_R,
        'E_star': E_star, 'T_at_Estar': T_scan[idx_star],
        'E_window': E_window, 'T_scan': T_scan,
        'T_caroli': T_caroli, 'T_svd': T_svd,
        'self_consistency': abs(T_caroli - T_svd) / (T_caroli + 1e-12),
    }


# ==========================================================================
# Locate V* (Fano-factor minimum) either from a precomputed npz or by
# scanning bias on the fly.
# ==========================================================================
def find_Fmin_voltage(npz_path):
    d = np.load(npz_path, allow_pickle=True)
    V_arr = d['V_bias_V']
    F_arr = d['Fano_factor']
    valid = V_arr > 1e-6
    V_v = V_arr[valid]; F_v = F_arr[valid]
    idx = int(np.argmin(F_v))
    return float(V_v[idx]), float(F_v[idx])


def quick_scan_Fmin(setup, with_eph, V_grid=None, energies=None):
    if V_grid is None:
        V_grid = np.linspace(0.1, 2.0, 21)
    if energies is None:
        energies = np.linspace(-3.0, 3.0, 121)
    F_list = []
    for V in V_grid:
        _, F = calculate_transport(setup, V, energies, with_eph=with_eph)
        F_list.append(F)
    F_arr = np.array(F_list)
    idx = int(np.argmin(F_arr))
    return float(V_grid[idx]), float(F_arr[idx])


# ==========================================================================
# Entry point
# ==========================================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--center', required=True,
                        help='Center-region Hamiltonian: .dat (Au, with SOC) '
                             'or .csv (C, no SOC).')
    parser.add_argument('--eph', action='store_true',
                        help='Include first-order Born e-ph self-energy.')
    parser.add_argument('--epc', default='EPC_Matrix_Final_eV.npy',
                        help='Path to EPC tensor (used only with --eph).')
    parser.add_argument('--scan-data', default='figure3_chain_data.npz',
                        help='Optional npz from figure3_chain_iv_fano.py to '
                             'read V* from. If absent, scan on the fly.')
    parser.add_argument('--out', default='figure3_channels_data.npz')
    args = parser.parse_args()

    setup = TransportSetup(
        center_path=args.center,
        eph_path=args.epc if args.eph else None,
    )
    orb_idx = make_orbital_index(setup.with_soc)

    # (1) Locate V* (Fano-factor minimum)
    if os.path.exists(args.scan_data):
        V_star, F_min = find_Fmin_voltage(args.scan_data)
    else:
        V_star, F_min = quick_scan_Fmin(setup, with_eph=args.eph)

    # (2) Build t-matrix at (V*, E*) and analyse
    energies = np.linspace(-3.0, 3.0, 121)
    info = compute_t_at_voltage(setup, V_star, energies,
                                with_eph=args.eph, n_E_window=41)
    res = channel_orbital_analysis(info['t'], info['Gr'], info['sqrtGR'],
                                   info['idx_R'], orb_idx, tau_threshold=0.05)

    np.savez(
        args.out,
        V_star          = V_star,
        F_min           = F_min,
        E_star          = info['E_star'],
        T_at_Estar      = info['T_at_Estar'],
        E_window        = info['E_window'],
        T_scan          = info['T_scan'],
        taus            = res['taus'],
        top1_s          = res['top1']['s'],
        top1_p          = res['top1']['p'],
        top1_d          = res['top1']['d'],
        top1_tau        = res['top1']['tau'],
        weighted_s      = res['weighted']['s'],
        weighted_p      = res['weighted']['p'],
        weighted_d      = res['weighted']['d'],
        weighted_sumtau = res['weighted']['sum_tau'],
        channels_kept   = res['channels_kept'],
        T_caroli        = info['T_caroli'],
        T_svd           = info['T_svd'],
        with_soc        = setup.with_soc,
        with_eph        = args.eph,
    )


if __name__ == '__main__':
    main()