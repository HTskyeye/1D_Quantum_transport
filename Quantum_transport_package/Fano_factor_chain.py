"""
=============================================================================
Figure 3 - Linear-chain (10-atom) NEGF transport between Au FCC electrodes.
            Computes elastic current I(V) and Fano factor F(V).
            Works for both Au (with SOC, 180-orbital) and C (no SOC,
            90-orbital) center regions, and toggles electron-phonon coupling
            via a single command-line flag.

Required input files:
    Au_chain_10_hr.dat        Wannier90 hr.dat for the 10-atom Au chain
                              (180 spinor orbitals, includes SOC).
                                              -- OR --
    90_carbonmatrix.csv       90 x 90 (no spin) Hamiltonian of the 10-atom
                              carbon chain, in the 9-orbital (s + 3p + 5d)
                              basis.

    EPC_Matrix_Final_eV.npy   Required only when --eph is set.
                              Mode-resolved e-ph coupling matrices,
                              shape (30, 180, 180), units eV. For a 90-orbital
                              center region the spinor matrices are reduced to
                              90 x 90 by spin-averaging the diagonal blocks.

Usage:
    python figure3_chain_iv_fano.py --center Au_chain_10_hr.dat
    python figure3_chain_iv_fano.py --center 90_carbonmatrix.csv
    python figure3_chain_iv_fano.py --center Au_chain_10_hr.dat --eph
    python figure3_chain_iv_fano.py --center 90_carbonmatrix.csv --eph

Output:
    figure3_chain_data.npz    bias grid V, current I(V), Fano factor F(V).
                              When --eph is set, results are computed with
                              first-order Born e-ph self-energy; otherwise
                              the calculation is purely elastic.
=============================================================================
"""

import argparse
import os
os.environ["MKL_NUM_THREADS"]      = "1"
os.environ["OMP_NUM_THREADS"]      = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd

import kwant


# ---------- Constants ----------
RY_TO_EV = 13.6056980659
ETA      = 1e-3                          # small imaginary part for G^r (eV)
KT       = 10 * 8.617333e-5              # electron / phonon kT at 10 K (eV)

N_ORB_NOSPIN     = 9                     # s + 3p + 5d
N_ORB_SPINOR     = 18                    # spinor block per atom
N_ATOMS          = 10
LEAD_CELL_DIM    = 81                    # 3x3 atoms * 9 orbitals

# Slater-Koster parameters for bulk Au (Ry -> eV); used only for the leads.
_params_ry = {
    'epsilon_s': -0.1584, 'epsilon_p': 0.3816, 'epsilon_d': -0.3283,
    'ss_sigma': -0.073,   'sp_sigma':   0.108,
    'pp_sigma':  0.286,   'pp_pi':     -0.075,
    'sd_sigma': -0.129,   'pd_sigma':   0.222, 'pd_pi':   -0.117,
    'dd_sigma': -0.224,   'dd_pi':      0.149, 'dd_delta': -0.038,
}
params_bulk = {k: v * RY_TO_EV for k, v in _params_ry.items()}

on_site_au_bulk = np.diag(
    [params_bulk['epsilon_s']]
    + [params_bulk['epsilon_p']] * 3
    + [params_bulk['epsilon_d']] * 5
).astype(complex)

# Phonon frequencies at the Gamma point (eV), 30 modes from dynmat.eig.
# Modes 0,1,2 are acoustic translations and have ~zero EPC norm (skipped).
PHONON_FREQS_EV = [
    0.000000000, 0.000000000, 0.000000000,
    0.023482578, 0.023700052, 0.025028320, 0.025042141,
    0.027970532, 0.028030569, 0.028478631, 0.028851933,
    0.029315951, 0.029531634, 0.029630125, 0.030534028,
    0.030587829, 0.030601390, 0.031300896, 0.032125614,
    0.034027830, 0.034114021, 0.034158955, 0.034729487,
    0.034861663, 0.035443204, 0.035707030, 0.036589858,
    0.036706678, 0.037339601, 0.038266271,
]


# ==========================================================================
# Slater-Koster 9x9 hopping matrix
# ==========================================================================
def calculate_hopping_matrix(l, m, n, p):
    H = np.zeros((9, 9), dtype=complex)

    ss = p['ss_sigma']; sp = p['sp_sigma']
    pps, ppp = p['pp_sigma'], p['pp_pi']
    sd  = p['sd_sigma']
    pds, pdp = p['pd_sigma'], p['pd_pi']
    dds, ddp, ddd = p['dd_sigma'], p['dd_pi'], p['dd_delta']

    l2, m2, n2 = l*l, m*m, n*n
    lm, ln, mn = l*m, l*n, m*n
    l2_m2  = l2 - m2
    l2_pm2 = l2 + m2
    sqrt3  = np.sqrt(3.0)

    H[0, 0] = ss
    H[0, 1] = l*sp; H[0, 2] = m*sp; H[0, 3] = n*sp

    H[1, 1] = l2*pps + (1-l2)*ppp
    H[1, 2] = lm*(pps - ppp)
    H[1, 3] = ln*(pps - ppp)
    H[2, 2] = m2*pps + (1-m2)*ppp
    H[2, 3] = mn*(pps - ppp)
    H[3, 3] = n2*pps + (1-n2)*ppp

    H[0, 4] = sqrt3*lm*sd
    H[0, 5] = sqrt3*mn*sd
    H[0, 6] = sqrt3*ln*sd
    H[0, 7] = (sqrt3/2)*l2_m2*sd
    H[0, 8] = (n2 - 0.5*l2_pm2)*sd

    H[1, 4] = sqrt3*l2*m*pds + m*(1 - 2*l2)*pdp
    H[1, 5] = sqrt3*l*m*n*pds - 2*l*m*n*pdp
    H[1, 6] = sqrt3*l2*n*pds + n*(1 - 2*l2)*pdp
    H[1, 7] = (sqrt3/2)*l*l2_m2*pds + l*(1 - l2_m2)*pdp
    H[1, 8] = l*(n2 - 0.5*l2_pm2)*pds - sqrt3*l*n2*pdp

    H[2, 4] = sqrt3*l*m2*pds + l*(1 - 2*m2)*pdp
    H[2, 5] = sqrt3*m2*n*pds + n*(1 - 2*m2)*pdp
    H[2, 6] = sqrt3*l*m*n*pds - 2*l*m*n*pdp
    H[2, 7] = (sqrt3/2)*m*l2_m2*pds - m*(1 + l2_m2)*pdp
    H[2, 8] = m*(n2 - 0.5*l2_pm2)*pds - sqrt3*m*n2*pdp

    H[3, 4] = sqrt3*l*m*n*pds - 2*l*m*n*pdp
    H[3, 5] = sqrt3*m*n2*pds + m*(1 - 2*n2)*pdp
    H[3, 6] = sqrt3*l*n2*pds + l*(1 - 2*n2)*pdp
    H[3, 7] = (sqrt3/2)*n*l2_m2*pds - n*l2_m2*pdp
    H[3, 8] = n*(n2 - 0.5*l2_pm2)*pds + sqrt3*n*l2_pm2*pdp

    H[4, 4] = 3*l2*m2*dds + (l2_pm2 - 4*l2*m2)*ddp + (n2 + l2*m2)*ddd
    H[4, 5] = 3*l*m2*n*dds + l*n*(1 - 4*m2)*ddp + l*n*(m2 - 1)*ddd
    H[4, 6] = 3*l2*m*n*dds + m*n*(1 - 4*l2)*ddp + m*n*(l2 - 1)*ddd
    H[4, 7] = 1.5*l*m*l2_m2*dds + 2*l*m*(m2 - l2)*ddp + 0.5*l*m*l2_m2*ddd
    H[4, 8] = sqrt3*l*m*(n2 - 0.5*l2_pm2)*dds - 2*sqrt3*l*m*n2*ddp + (sqrt3/2)*l*m*(1 + n2)*ddd

    H[5, 5] = 3*m2*n2*dds + (l2_pm2 - 4*m2*n2)*ddp + (l2 + m2*n2)*ddd
    H[5, 6] = 3*l*m*n2*dds + l*m*(1 - 4*n2)*ddp + l*m*(n2 - 1)*ddd
    H[5, 7] = 1.5*m*n*l2_m2*dds - m*n*(1 + 2*(l2 - m2))*ddp + m*n*(1 + 0.5*(l2 - m2))*ddd
    H[5, 8] = sqrt3*m*n*(n2 - 0.5*l2_pm2)*dds + sqrt3*m*n*(l2_pm2 - n2)*ddp - (sqrt3/2)*m*n*l2_pm2*ddd

    H[6, 6] = 3*l2*n2*dds + (l2_pm2 - 4*l2*n2)*ddp + (m2 + l2*n2)*ddd
    H[6, 7] = 1.5*l*n*l2_m2*dds + l*n*(1 - 2*(l2 - m2))*ddp - l*n*(1 - 0.5*(l2 - m2))*ddd
    H[6, 8] = sqrt3*l*n*(n2 - 0.5*l2_pm2)*dds + sqrt3*l*n*(l2_pm2 - n2)*ddp - (sqrt3/2)*l*n*l2_pm2*ddd

    H[7, 7] = 0.75*l2_m2**2*dds + (l2_pm2 - l2_m2**2)*ddp + (n2 + 0.25*l2_m2**2)*ddd
    H[7, 8] = (sqrt3/2)*l2_m2*(n2 - 0.5*l2_pm2)*dds + sqrt3*n2*(m2 - l2)*ddp + (sqrt3/4)*(1 + n2)*l2_m2*ddd

    H[8, 8] = (n2 - 0.5*l2_pm2)**2*dds + 3*n2*l2_pm2*ddp + 0.75*l2_pm2**2*ddd

    for i in range(9):
        for j in range(i + 1, 9):
            H[j, i] = np.conj(H[i, j])
    return H


def calculate_tmatrix_orbital():
    """81 x 9 projection from lead unit cell to the contact atom (no spin)."""
    d = 1 / np.sqrt(2)
    m1 = calculate_hopping_matrix( 0,  d,  d, params_bulk)
    m2 = calculate_hopping_matrix(-d,  d,  0, params_bulk)
    m3 = calculate_hopping_matrix(-d,  0,  d, params_bulk)

    blocks = [[np.zeros((9, 9))] for _ in range(9)]
    blocks[4][0] = m1
    blocks[5][0] = m2
    blocks[7][0] = m3
    return np.block(blocks)


def expand_to_spinor(M_orb):
    """Promote a non-spin matrix to spinor space: M_spinor = I_2 (x) M_orb."""
    return np.kron(np.eye(2, dtype=complex), M_orb)


# ==========================================================================
# Semi-infinite Au FCC lead (kwant)
# ==========================================================================
def make_lead_system_kwant(direction=-1):
    a = 4.08
    prim_vecs = np.array([[0, a/2, a/2],
                          [a/2, 0, a/2],
                          [a/2, a/2, 0]])
    lat = kwant.lattice.Monatomic(prim_vecs, name='Au', norbs=9)

    sym  = kwant.TranslationalSymmetry(lat.vec((direction, 0, 0)))
    lead = kwant.Builder(sym)

    d = 1 / np.sqrt(2)
    hop1 = calculate_hopping_matrix(0, d, d, params_bulk)
    hop2 = calculate_hopping_matrix(d, 0, d, params_bulk)
    hop3 = calculate_hopping_matrix(d, d, 0, params_bulk)

    for j in range(-1, 2):
        for k in range(-1, 2):
            lead[lat(0, j, k)] = on_site_au_bulk

    lead[(lat(0, 0, 0), lat(0, 0,  1))] = hop3
    lead[(lat(0, 0, 0), lat(0, 0, -1))] = hop3
    lead[(lat(0, 0, 0), lat(0, 1,  0))] = hop2
    lead[(lat(0, 0, 0), lat(0, -1, 0))] = hop2
    lead[(lat(0, -1, 1),  lat(0, 0,  1))] = hop2
    lead[(lat(0, -1, 1),  lat(0, -1, 0))] = hop3
    lead[(lat(0, -1, -1), lat(0, -1, 0))] = hop3
    lead[(lat(0, -1, -1), lat(0, 0, -1))] = hop2
    lead[(lat(0, 1, -1),  lat(0, 0, -1))] = hop2
    lead[(lat(0, 1, -1),  lat(0, 1,  0))] = hop3
    lead[(lat(0, 1, 1),   lat(0, 1,  0))] = hop3
    lead[(lat(0, 1, 1),   lat(0, 0,  1))] = hop2

    for j in range(-1, 2):
        for k in range(-1, 2):
            lead[(lat(0, j, k), lat(-1, j, k))] = hop1

    cross_hops = [
        ((-1,  0,  1), (0,  0,  0), ( d, 0, -d)),
        ((-1,  1,  0), (0,  0,  0), ( d, -d, 0)),
        ((-1, -1,  1), (0, -1,  0), ( d, 0, -d)),
        ((-1,  0,  0), (0, -1,  0), ( d, -d, 0)),
        ((-1,  0,  0), (0,  0, -1), ( d, 0, -d)),
        ((-1,  1, -1), (0,  0, -1), ( d, -d, 0)),
        ((-1, -1,  0), (0, -1, -1), ( d, 0, -d)),
        ((-1,  0, -1), (0, -1, -1), ( d, -d, 0)),
        ((-1,  1,  0), (0,  1, -1), ( d, 0, -d)),
        ((-1,  1,  1), (0,  1,  0), ( d, 0, -d)),
        ((-1,  0,  1), (0, -1,  1), ( d, -d, 0)),
        ((-1,  1,  1), (0,  0,  1), ( d, -d, 0)),
    ]
    for site_a, site_b, dir_vec in cross_hops:
        lead[(lat(*site_a), lat(*site_b))] = calculate_hopping_matrix(*dir_vec, params_bulk)

    return lead.finalized()


# ==========================================================================
# Center-region Hamiltonian loaders (auto-dispatch by file extension)
# ==========================================================================
def load_wannier_hr(path, expected_norb=180):
    """Wannier90 hr.dat -> 180 x 180 spinor Hamiltonian (with SOC)."""
    with open(path) as f:
        lines = f.readlines()
    n_orb = int(lines[1].strip())
    n_R   = int(lines[2].strip())
    if n_orb != expected_norb:
        raise ValueError(f"hr.dat n_orb={n_orb} does not match expected {expected_norb}.")
    ndegen_lines = (n_R + 14) // 15
    header_lines = 3 + ndegen_lines
    H = np.zeros((n_orb, n_orb), dtype=complex)
    for line in lines[header_lines:header_lines + n_orb*n_orb]:
        parts = line.split()
        Rx, Ry, Rz = int(parts[0]), int(parts[1]), int(parts[2])
        if (Rx, Ry, Rz) != (0, 0, 0):
            continue
        m, n_  = int(parts[3]), int(parts[4])
        re, im = float(parts[5]), float(parts[6])
        H[m-1, n_-1] = re + 1j*im
    return 0.5 * (H + H.conj().T)


def load_center_csv(path, expected_norb=90):
    """CSV -> 90 x 90 non-spin Hamiltonian."""
    df = pd.read_csv(path, header=None)

    def parse_complex(s):
        try:
            return complex(str(s).replace('i', 'j')
                                  .replace('(', '').replace(')', '')
                                  .replace(' ', ''))
        except Exception:
            return 0.0j

    H = (df.map(parse_complex) if hasattr(df, 'map')
         else df.applymap(parse_complex)).values.astype(complex)
    if H.shape != (expected_norb, expected_norb):
        raise ValueError(f"csv shape {H.shape} != ({expected_norb}, {expected_norb})")
    return 0.5 * (H + H.conj().T)


def load_center_hamiltonian(path):
    """Dispatch on file extension. Returns (H, with_soc, dim_wire, n_orb_per_atom)."""
    ext = os.path.splitext(path)[1].lower()
    if ext == '.dat':
        H = load_wannier_hr(path, expected_norb=N_ATOMS * N_ORB_SPINOR)
        return H, True, N_ATOMS * N_ORB_SPINOR, N_ORB_SPINOR
    elif ext == '.csv':
        H = load_center_csv(path, expected_norb=N_ATOMS * N_ORB_NOSPIN)
        return H, False, N_ATOMS * N_ORB_NOSPIN, N_ORB_NOSPIN
    else:
        raise ValueError(f"Unsupported center-Hamiltonian extension: {ext}")


# ==========================================================================
# EPC loader. For 180-orbital center region the spinor matrices are kept;
# for 90-orbital center region they are reduced to 90 x 90 by spin-averaging
# the diagonal blocks (orbital-major spin-minor convention).
# ==========================================================================
def trace_out_spin_180_to_90(M_180):
    M_90 = np.zeros((90, 90), dtype=complex)
    for i in range(N_ATOMS):
        for j in range(N_ATOMS):
            block_180 = M_180[i*18:(i+1)*18, j*18:(j+1)*18]
            UU = block_180[0::2, 0::2]
            DD = block_180[1::2, 1::2]
            M_90[i*9:(i+1)*9, j*9:(j+1)*9] = 0.5 * (UU + DD)
    return M_90


def bose_einstein(omega, kT):
    if omega <= 1e-6:
        return 0.0
    arg = np.clip(omega / kT, 0.0, 700.0)
    return 1.0 / (np.exp(arg) - 1.0)


def load_epc_top_modes(path, with_soc, n_top=5, norm_tol=1e-6):
    """Load (30, 180, 180) EPC tensor, drop zero (acoustic) modes, keep top n_top
    by Frobenius norm. Reduce to 90 x 90 if the center region has no spin."""
    epc_full = np.load(path)
    if epc_full.shape != (30, 180, 180):
        raise ValueError(f"EPC shape {epc_full.shape} != (30, 180, 180).")

    fnorms = np.array([np.linalg.norm(epc_full[k]) for k in range(epc_full.shape[0])])
    order  = np.argsort(-fnorms)

    selected = []
    for k in order:
        if fnorms[k] < norm_tol:
            continue
        selected.append(int(k))
        if len(selected) >= n_top:
            break
    if len(selected) < n_top:
        raise RuntimeError(f"Only {len(selected)} non-zero EPC modes found; need {n_top}.")

    modes_M, modes_w, modes_n = [], [], []
    for k in selected:
        M = 0.5 * (epc_full[k] + epc_full[k].conj().T)
        if not with_soc:
            M = trace_out_spin_180_to_90(M)
            M = 0.5 * (M + M.conj().T)
        omega = float(PHONON_FREQS_EV[k])
        modes_M.append(M.astype(np.complex128))
        modes_w.append(omega)
        modes_n.append(bose_einstein(omega, KT))

    return modes_M, modes_w, modes_n, selected


# ==========================================================================
# Build module: assembles the dispatch-dependent globals once.
# ==========================================================================
class TransportSetup:
    def __init__(self, center_path, eph_path=None):
        self.H_wire_base, self.with_soc, self.dim_wire, self.n_orb = \
            load_center_hamiltonian(center_path)

        # Lead-cell (81) -> contact-atom (n_orb) projection map
        t_map = calculate_tmatrix_orbital()
        if self.with_soc:
            t_map = expand_to_spinor(t_map)              # (162, 18)
        self.t_map = t_map

        self.lead_L = make_lead_system_kwant(direction=-1)
        self.lead_R = make_lead_system_kwant(direction=+1)

        if eph_path is not None:
            self.epc_M, self.epc_w, self.epc_n, self.epc_idx = \
                load_epc_top_modes(eph_path, with_soc=self.with_soc, n_top=5)
        else:
            self.epc_M = self.epc_w = self.epc_n = self.epc_idx = None

    # ------------------------------------------------------------------
    def lead_selfenergy(self, lead, E):
        """Surface self-energy promoted to the contact-atom space (n_orb x n_orb
        after projection). Returns the lead-cell-sized matrix (81 or 162)."""
        Sigma_orb = lead.selfenergy(E)
        if self.with_soc:
            return expand_to_spinor(Sigma_orb)           # (162, 162)
        return Sigma_orb                                 # (81, 81)

    def calculate_lead_self_energies(self, E, voltage):
        mu_L = +voltage / 2.0
        mu_R = -voltage / 2.0

        SigL_lead = self.lead_selfenergy(self.lead_L, E - mu_L)
        SigR_lead = self.lead_selfenergy(self.lead_R, E - mu_R)

        tH       = self.t_map.conj().T
        SigL_eff = tH @ SigL_lead @ self.t_map           # (n_orb, n_orb)
        SigR_eff = tH @ SigR_lead @ self.t_map

        Sigma_L = np.zeros((self.dim_wire, self.dim_wire), dtype=complex)
        Sigma_R = np.zeros((self.dim_wire, self.dim_wire), dtype=complex)
        Sigma_L[0:self.n_orb,  0:self.n_orb]  = SigL_eff
        Sigma_R[-self.n_orb:, -self.n_orb:]   = SigR_eff
        return Sigma_L, Sigma_R

    def build_H_system_linear_drop(self, voltage):
        """10-atom chain Hamiltonian with linear potential drop along the chain:
        site i = +V/2 - i V / (N - 1)."""
        H = self.H_wire_base.copy()
        for i in range(N_ATOMS):
            V_site = (voltage / 2.0) - i * (voltage / (N_ATOMS - 1.0))
            s = i * self.n_orb
            idx = np.arange(s, s + self.n_orb)
            H[idx, idx] += V_site
        return H


# ==========================================================================
# NEGF: elastic G^0_r, G^0_<, G^0_>
# ==========================================================================
def fermi(E, mu, kT=KT):
    arg = np.clip((E - mu) / kT, -100.0, 100.0)
    return 1.0 / (np.exp(arg) + 1.0)


def precompute_G0_lesser_greater(setup, voltage, E_grid):
    mu_L = +voltage / 2.0
    mu_R = -voltage / 2.0

    H_sys = setup.build_H_system_linear_drop(voltage)
    eyeN  = np.eye(setup.dim_wire, dtype=complex)
    NE    = len(E_grid)

    G0_r = np.empty((NE, setup.dim_wire, setup.dim_wire), dtype=np.complex128)
    G0_l = np.empty((NE, setup.dim_wire, setup.dim_wire), dtype=np.complex128)
    G0_g = np.empty((NE, setup.dim_wire, setup.dim_wire), dtype=np.complex128)

    for k, E in enumerate(E_grid):
        Sigma_L, Sigma_R = setup.calculate_lead_self_energies(E, voltage)
        Gam_L = 1j * (Sigma_L - Sigma_L.conj().T)
        Gam_R = 1j * (Sigma_R - Sigma_R.conj().T)
        Gr = np.linalg.solve((E + 1j*ETA) * eyeN - H_sys - Sigma_L - Sigma_R, eyeN)
        Ga = Gr.conj().T
        fL = fermi(E, mu_L); fR = fermi(E, mu_R)
        Sig_lt =  1j * (fL * Gam_L + fR * Gam_R)
        Sig_gt = -1j * ((1-fL) * Gam_L + (1-fR) * Gam_R)
        G0_r[k] = Gr
        G0_l[k] = Gr @ Sig_lt @ Ga
        G0_g[k] = Gr @ Sig_gt @ Ga

    return {'r': G0_r, '<': G0_l, '>': G0_g, 'E': np.array(E_grid)}


def shift_index(E_grid, E_target):
    if E_target < E_grid[0] or E_target > E_grid[-1]:
        return None
    idx = int(np.round((E_target - E_grid[0]) / (E_grid[1] - E_grid[0])))
    return max(0, min(len(E_grid)-1, idx))


def build_eph_self_energy(setup, G0_dict, E_grid):
    """First-order Born e-ph self-energy:
        Sigma^>(E) = sum_v M_v [n_v G^>_0(E+w_v) + (n_v+1) G^>_0(E-w_v)] M_v
        Sigma^<(E) = sum_v M_v [n_v G^<_0(E-w_v) + (n_v+1) G^<_0(E+w_v)] M_v
        Sigma^r(E) ~ -i/2 (Sigma^> - Sigma^<)        (Hilbert real part dropped)
    """
    NE = len(E_grid)
    N  = setup.dim_wire
    G0_l = G0_dict['<']
    G0_g = G0_dict['>']

    Sig_ph_lt = np.zeros((NE, N, N), dtype=np.complex128)
    Sig_ph_gt = np.zeros((NE, N, N), dtype=np.complex128)

    for M, w, nb in zip(setup.epc_M, setup.epc_w, setup.epc_n):
        for k, E in enumerate(E_grid):
            i_plus  = shift_index(E_grid, E + w)
            i_minus = shift_index(E_grid, E - w)
            Gg_plus  = G0_g[i_plus]  if i_plus  is not None else 0
            Gg_minus = G0_g[i_minus] if i_minus is not None else 0
            Gl_plus  = G0_l[i_plus]  if i_plus  is not None else 0
            Gl_minus = G0_l[i_minus] if i_minus is not None else 0
            inner_gt = nb * Gg_plus  + (nb + 1) * Gg_minus
            inner_lt = nb * Gl_minus + (nb + 1) * Gl_plus
            if isinstance(inner_gt, np.ndarray):
                Sig_ph_gt[k] += M @ inner_gt @ M
            if isinstance(inner_lt, np.ndarray):
                Sig_ph_lt[k] += M @ inner_lt @ M

    Sig_ph_r = -0.5j * (Sig_ph_gt - Sig_ph_lt)
    return Sig_ph_r, Sig_ph_lt, Sig_ph_gt


# ==========================================================================
# Transport observables: current and Fano factor
# ==========================================================================
def calculate_transport(setup, voltage, E_grid, with_eph):
    """Return (I, F). F = S/|I| with Buttiker-Lesovik thermal + shot terms."""
    mu_L = +voltage / 2.0
    mu_R = -voltage / 2.0

    H_sys = setup.build_H_system_linear_drop(voltage)
    eyeN  = np.eye(setup.dim_wire, dtype=complex)
    dE    = E_grid[1] - E_grid[0]

    if with_eph:
        G0_dict = precompute_G0_lesser_greater(setup, voltage, E_grid)
        Sig_ph_r, _, _ = build_eph_self_energy(setup, G0_dict, E_grid)

    I_int = 0.0
    S_int = 0.0
    for k, E in enumerate(E_grid):
        Sigma_L, Sigma_R = setup.calculate_lead_self_energies(E, voltage)
        Gam_L = 1j * (Sigma_L - Sigma_L.conj().T)
        Gam_R = 1j * (Sigma_R - Sigma_R.conj().T)

        Sig_total_r = Sigma_L + Sigma_R
        if with_eph:
            Sig_total_r = Sig_total_r + Sig_ph_r[k]

        Gr = np.linalg.solve((E + 1j*ETA) * eyeN - H_sys - Sig_total_r, eyeN)
        Ga = Gr.conj().T

        T_E = np.real(np.trace(Gam_L @ Gr @ Gam_R @ Ga))
        fL  = fermi(E, mu_L); fR = fermi(E, mu_R)

        I_int += T_E * (fL - fR)
        therm  = T_E * (fL*(1-fL) + fR*(1-fR))
        shot   = T_E * (1.0 - T_E) * (fL - fR)**2
        S_int += therm + shot

    I_int *= dE; S_int *= dE
    F = S_int / abs(I_int) if abs(I_int) > 1e-12 else 0.0
    return float(I_int), float(F)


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
    parser.add_argument('--out', default='figure3_chain_data.npz')
    args = parser.parse_args()

    setup = TransportSetup(
        center_path=args.center,
        eph_path=args.epc if args.eph else None,
    )

    V_scan   = np.linspace(0.0, 2.0, 41)
    energies = np.linspace(-3.0, 3.0, 121)

    I_arr, F_arr = [], []
    for V in V_scan:
        if V == 0.0:
            I_arr.append(0.0); F_arr.append(0.0); continue
        I, F = calculate_transport(setup, V, energies, with_eph=args.eph)
        I_arr.append(I); F_arr.append(F)

    np.savez(
        args.out,
        V_bias_V    = V_scan,
        I_arb       = np.array(I_arr),
        Fano_factor = np.array(F_arr),
        with_soc    = setup.with_soc,
        with_eph    = args.eph,
    )


if __name__ == '__main__':
    main()