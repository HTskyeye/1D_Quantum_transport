"""
=============================================================================
Figure 5 - MIM (10Au-vacuum-10Au) Fano factor F(V) = S / |I| via NEGF + SOC.

            For each bias V the script computes the Caroli transmission
                T(E) = Tr[ Gamma_L G^r Gamma_R G^a ]
            and the Buttiker-Lesovik shot + thermal noise integrand
                I(V) = sum_E T(E) [f_L - f_R] dE
                S(V) = sum_E { T(E) [f_L(1 - f_L) + f_R(1 - f_R)]
                              + T(E) (1 - T(E)) (f_L - f_R)^2 } dE
                F(V) = S / |I|
            in two regimes:
              * elastic    (no e-ph self-energy)
              * with e-ph  (first-order Born self-energy with SOC)

            Implementation: PyTorch on GPU, complex128 (FP64), batched over
            the energy grid; lead self-energies are pre-cached on a wider
            grid and looked up by integer index shifts under bias.

Required input files:
    Au_chain_10_hr.dat        Wannier90 hr.dat for the 10-atom Au chain
                              (180 spinor orbitals, includes SOC).
    EPC_Matrix_Final_eV.npy   Mode-resolved e-ph coupling matrices,
                              shape (30, 180, 180), units eV. Three acoustic
                              modes have ~zero norm and are skipped.

Usage:
    python figure5_MIM_fano.py

Output:
    figure5_MIM_fano_data.npz
        V grid, I(V) and F(V) for both elastic and with-eph regimes,
        plus EPC mode metadata.
=============================================================================
"""

import os
os.environ["MKL_NUM_THREADS"]      = "1"
os.environ["OMP_NUM_THREADS"]      = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np
import torch

import kwant


# ---------- PyTorch device / dtype ----------
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
CDTYPE = torch.complex128                          # FP64 complex
RDTYPE = torch.float64


# ---------- Constants ----------
RY_TO_EV = 13.6056980659
ETA      = 1e-3                                    # G^r imaginary part (eV)
KT_ELEC  = 10 * 8.617333e-5                        # ~10K
KT_PHON  = 10 * 8.617333e-5

N_ORB_NOSPIN     = 9
N_ORB_SPINOR     = 18
N_ATOMS_PER_WIRE = 10
DIM_WIRE         = N_ATOMS_PER_WIRE * N_ORB_SPINOR    # 180
DIM_SYS          = 2 * DIM_WIRE                        # 360

# 360-block index ranges
IDX_LEFT_CONTACT  = (0, N_ORB_SPINOR)
IDX_RIGHT_CONTACT = (DIM_SYS - N_ORB_SPINOR, DIM_SYS)
IDX_LEFT_TIP      = (DIM_WIRE - N_ORB_SPINOR, DIM_WIRE)
IDX_RIGHT_TIP     = (DIM_WIRE, DIM_WIRE + N_ORB_SPINOR)

# Slater-Koster parameters for bulk Au (Ry -> eV); lead only.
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

# Phonon frequencies at the Gamma point (eV), 30 modes.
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
# Slater-Koster 9x9 hopping (numpy, used only at initialization)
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
    H[1, 2] = lm*(pps - ppp); H[1, 3] = ln*(pps - ppp)
    H[2, 2] = m2*pps + (1-m2)*ppp; H[2, 3] = mn*(pps - ppp)
    H[3, 3] = n2*pps + (1-n2)*ppp

    H[0, 4] = sqrt3*lm*sd; H[0, 5] = sqrt3*mn*sd
    H[0, 6] = sqrt3*ln*sd; H[0, 7] = (sqrt3/2)*l2_m2*sd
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
    return np.kron(np.eye(2, dtype=complex), M_orb)


# ==========================================================================
# Semi-infinite Au FCC lead (kwant)
# ==========================================================================
def make_lead_system_kwant(direction=-1):
    a = 4.08
    prim_vecs = np.array([[0, a/2, a/2], [a/2, 0, a/2], [a/2, a/2, 0]])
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
# Center-region Hamiltonian (180 x 180, with SOC) from Wannier90 hr.dat
# ==========================================================================
def load_wannier_hr(path, expected_norb=DIM_WIRE):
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


# ==========================================================================
# EPC loader: keep all non-zero modes (typically 27 of 30)
# ==========================================================================
def bose_einstein(omega, kT):
    if omega <= 1e-6:
        return 0.0
    arg = np.clip(omega / kT, 0.0, 700.0)
    return 1.0 / (np.exp(arg) - 1.0)


def load_epc_modes(path, n_top=None, norm_tol=1e-6):
    """Embed each (180, 180) chain matrix as a block-diagonal (360, 360) on
    the two MIM wires. Acoustic translation modes (~zero norm) are skipped."""
    epc_full = np.load(path)
    fnorms = np.array([np.linalg.norm(epc_full[k]) for k in range(epc_full.shape[0])])
    order  = np.argsort(-fnorms)
    nonzero = [int(k) for k in order if fnorms[k] >= norm_tol]
    selected = nonzero if n_top is None else nonzero[:n_top]

    n_use = len(selected)
    M_array = np.zeros((n_use, DIM_SYS, DIM_SYS), dtype=np.complex128)
    omegas  = np.zeros(n_use)
    n_bose  = np.zeros(n_use)
    for r, k in enumerate(selected):
        M_chain = 0.5 * (epc_full[k] + epc_full[k].conj().T)
        M_array[r, 0:DIM_WIRE, 0:DIM_WIRE]               = M_chain
        M_array[r, DIM_WIRE:DIM_SYS, DIM_WIRE:DIM_SYS]   = M_chain
        omegas[r] = PHONON_FREQS_EV[k]
        n_bose[r] = bose_einstein(omegas[r], KT_PHON)
    return M_array, omegas, n_bose, selected


# ==========================================================================
# Fano solver: Caroli T(E) -> Buttiker-Lesovik I, S, F.
# Two regimes per V: elastic and with first-order Born e-ph self-energy.
# ==========================================================================
class FanoSolverGPU:
    def __init__(self, H_wire_base, M_eph_array, omegas, n_bose,
                 lead_L, lead_R, t_map_spinor, T_vac_spinor,
                 V_grid, E_grid):
        self.device = DEVICE
        self.cdtype = CDTYPE
        self.rdtype = RDTYPE

        self.NE = len(E_grid)
        self.NV = len(V_grid)
        self.N  = DIM_SYS

        self.E_grid = torch.tensor(E_grid, dtype=self.rdtype, device=self.device)
        self.V_grid = V_grid
        self.dE     = float(E_grid[1] - E_grid[0])

        # Static tensors
        self.H_wire   = torch.tensor(H_wire_base, dtype=self.cdtype, device=self.device)
        self.eye_wire = torch.eye(DIM_WIRE, dtype=self.cdtype, device=self.device)
        self.eye_sys  = torch.eye(self.N, dtype=self.cdtype, device=self.device)
        self.T_vac    = torch.tensor(T_vac_spinor, dtype=self.cdtype, device=self.device)

        # EPC tensors
        self.M_eph  = torch.tensor(M_eph_array, dtype=self.cdtype, device=self.device)
        self.omegas = torch.tensor(omegas, dtype=self.rdtype, device=self.device)
        self.n_bose = torch.tensor(n_bose, dtype=self.rdtype, device=self.device)
        self.n_modes = len(omegas)

        # Pre-cache lead self-energies on a wider grid
        self._cache_lead_selfenergies(lead_L, lead_R, t_map_spinor)

        # Energy-shift indices for each phonon mode
        self.eph_shifts = [int(round(float(w) / self.dE))
                           for w in self.omegas.cpu().numpy()]

    # ------------------------------------------------------------------
    def _cache_lead_selfenergies(self, lead_L, lead_R, t_map_spinor):
        V_max = float(np.max(np.abs(self.V_grid)))
        n_pad = int(np.ceil((V_max/2 + self.dE) / self.dE))
        E_ext = np.concatenate([
            self.E_grid[0].item() - np.arange(n_pad, 0, -1) * self.dE,
            self.E_grid.cpu().numpy(),
            self.E_grid[-1].item() + np.arange(1, n_pad + 1) * self.dE,
        ])
        self.E_ext_n_left = n_pad
        self.NE_ext = len(E_ext)

        t_map_dag = t_map_spinor.conj().T
        SigL_18 = np.zeros((self.NE_ext, N_ORB_SPINOR, N_ORB_SPINOR), dtype=np.complex128)
        SigR_18 = np.zeros((self.NE_ext, N_ORB_SPINOR, N_ORB_SPINOR), dtype=np.complex128)

        for k, E in enumerate(E_ext):
            Sigma_L_orb = lead_L.selfenergy(E)
            Sigma_R_orb = lead_R.selfenergy(E)
            Sigma_L_spinor = np.kron(np.eye(2), Sigma_L_orb)
            Sigma_R_spinor = np.kron(np.eye(2), Sigma_R_orb)
            SigL_18[k] = t_map_dag @ Sigma_L_spinor @ t_map_spinor
            SigR_18[k] = t_map_dag @ Sigma_R_spinor @ t_map_spinor

        self.SigL_18 = torch.tensor(SigL_18, dtype=self.cdtype, device=self.device)
        self.SigR_18 = torch.tensor(SigR_18, dtype=self.cdtype, device=self.device)

    def _get_lead_self_energies_for_V(self, voltage):
        """Index-shift lookup: left lead at E - V/2, right lead at E + V/2."""
        shift_V = int(round((voltage / 2.0) / self.dE))
        i0 = self.E_ext_n_left
        idx_L = i0 + torch.arange(self.NE, device=self.device) - shift_V
        idx_R = i0 + torch.arange(self.NE, device=self.device) + shift_V
        idx_L = torch.clamp(idx_L, 0, self.NE_ext - 1)
        idx_R = torch.clamp(idx_R, 0, self.NE_ext - 1)
        SigL_18_b = self.SigL_18[idx_L]
        SigR_18_b = self.SigR_18[idx_R]

        Sigma_L = torch.zeros(self.NE, self.N, self.N, dtype=self.cdtype, device=self.device)
        Sigma_R = torch.zeros(self.NE, self.N, self.N, dtype=self.cdtype, device=self.device)
        Sigma_L[:, IDX_LEFT_CONTACT[0]:IDX_LEFT_CONTACT[1],
                   IDX_LEFT_CONTACT[0]:IDX_LEFT_CONTACT[1]]   = SigL_18_b
        Sigma_R[:, IDX_RIGHT_CONTACT[0]:IDX_RIGHT_CONTACT[1],
                   IDX_RIGHT_CONTACT[0]:IDX_RIGHT_CONTACT[1]] = SigR_18_b
        return Sigma_L, Sigma_R

    def _build_H_sys(self, voltage):
        """Build the 360x360 biased two-wire spinor Hamiltonian."""
        H = torch.zeros(self.N, self.N, dtype=self.cdtype, device=self.device)
        v2 = voltage / 2.0
        H[0:DIM_WIRE, 0:DIM_WIRE]       = self.H_wire + v2 * self.eye_wire
        H[DIM_WIRE:self.N, DIM_WIRE:self.N] = self.H_wire - v2 * self.eye_wire
        H[IDX_LEFT_TIP[0]:IDX_LEFT_TIP[1],
          IDX_RIGHT_TIP[0]:IDX_RIGHT_TIP[1]] = self.T_vac
        H[IDX_RIGHT_TIP[0]:IDX_RIGHT_TIP[1],
          IDX_LEFT_TIP[0]:IDX_LEFT_TIP[1]]   = self.T_vac.conj().T
        return H

    @staticmethod
    def _fermi_batch(E_batch, mu, kT=KT_ELEC):
        x = torch.clamp((E_batch - mu) / kT, -100.0, 100.0)
        return 1.0 / (torch.exp(x) + 1.0)

    def _shift_E(self, G_batch, shift):
        """Shift along the energy axis: out[k] = G[k+shift] (zero outside)."""
        if shift == 0:
            return G_batch.clone()
        NE = G_batch.shape[0]
        out = torch.zeros_like(G_batch)
        if shift > 0:
            out[:NE - shift] = G_batch[shift:]
        else:
            s = -shift
            out[s:] = G_batch[:NE - s]
        return out

    # ------------------------------------------------------------------
    def compute_G0_batch(self, voltage):
        """Bare (no e-ph) G^0_r, G^0_<, G^0_> over all NE energies."""
        mu_L = +voltage / 2.0
        mu_R = -voltage / 2.0
        H_sys = self._build_H_sys(voltage)
        Sigma_L, Sigma_R = self._get_lead_self_energies_for_V(voltage)
        Gam_L = 1j * (Sigma_L - Sigma_L.conj().transpose(-1, -2))
        Gam_R = 1j * (Sigma_R - Sigma_R.conj().transpose(-1, -2))

        E_complex = (self.E_grid + 1j * ETA).to(self.cdtype)
        A = E_complex[:, None, None] * self.eye_sys[None, :, :] \
            - H_sys[None, :, :] - Sigma_L - Sigma_R
        Gr = torch.linalg.solve(A, self.eye_sys[None].expand(self.NE, -1, -1))
        Ga = Gr.conj().transpose(-1, -2)

        fL = self._fermi_batch(self.E_grid, mu_L).to(self.cdtype)
        fR = self._fermi_batch(self.E_grid, mu_R).to(self.cdtype)
        Sig_lt =  1j * (fL[:, None, None] * Gam_L + fR[:, None, None] * Gam_R)
        Sig_gt = -1j * ((1 - fL)[:, None, None] * Gam_L
                        + (1 - fR)[:, None, None] * Gam_R)

        Gl = Gr @ Sig_lt @ Ga
        Gg = Gr @ Sig_gt @ Ga
        return Gr, Gl, Gg, Sigma_L, Sigma_R, Gam_L, Gam_R

    def compute_eph_self_energy_r(self, Gl0, Gg0):
        """First-order Born retarded e-ph self-energy
                Sigma^r_ph = -i/2 (Sigma^>_ph - Sigma^<_ph),
        accumulated in place across all phonon modes."""
        Sig_ph_lt = torch.zeros_like(Gl0)
        Sig_ph_gt = torch.zeros_like(Gg0)

        for nu in range(self.n_modes):
            shift = self.eph_shifts[nu]
            nb    = self.n_bose[nu].item()
            M     = self.M_eph[nu]

            inner_gt = self._shift_E(Gg0, +shift); inner_gt.mul_(nb)
            tmp      = self._shift_E(Gg0, -shift)
            inner_gt.add_(tmp, alpha=(nb + 1.0)); del tmp
            Sig_ph_gt.add_(M @ inner_gt @ M); del inner_gt

            inner_lt = self._shift_E(Gl0, -shift); inner_lt.mul_(nb)
            tmp      = self._shift_E(Gl0, +shift)
            inner_lt.add_(tmp, alpha=(nb + 1.0)); del tmp
            Sig_ph_lt.add_(M @ inner_lt @ M); del inner_lt

        Sig_ph_r = -0.5j * (Sig_ph_gt - Sig_ph_lt)
        del Sig_ph_lt, Sig_ph_gt
        return Sig_ph_r

    # ------------------------------------------------------------------
    def compute_transmission_elastic(self, voltage):
        """Caroli T(E) without e-ph self-energy (much cheaper)."""
        H_sys = self._build_H_sys(voltage)
        Sigma_L, Sigma_R = self._get_lead_self_energies_for_V(voltage)
        Gam_L = 1j * (Sigma_L - Sigma_L.conj().transpose(-1, -2))
        Gam_R = 1j * (Sigma_R - Sigma_R.conj().transpose(-1, -2))

        E_complex = (self.E_grid + 1j * ETA).to(self.cdtype)
        A = E_complex[:, None, None] * self.eye_sys[None] \
            - H_sys[None] - Sigma_L - Sigma_R
        Gr = torch.linalg.solve(A, self.eye_sys[None].expand(self.NE, -1, -1))
        del A
        Ga = Gr.conj().transpose(-1, -2)

        Gr_GamR_Ga = Gr @ (Gam_R @ Ga)
        T_array = torch.einsum('kij, kji -> k', Gam_L, Gr_GamR_Ga).real

        mu_L = +voltage / 2.0
        mu_R = -voltage / 2.0
        fL = self._fermi_batch(self.E_grid, mu_L)
        fR = self._fermi_batch(self.E_grid, mu_R)
        return T_array, fL, fR

    def compute_transmission_with_eph(self, voltage):
        """Caroli T(E) with first-order Born e-ph self-energy:
        compute G^0_</> first, build Sigma^r_ph, recompute G^r_full, then T."""
        Gr0, Gl0, Gg0, Sigma_L, Sigma_R, Gam_L, Gam_R = \
            self.compute_G0_batch(voltage)
        del Gr0

        Sig_ph_r = self.compute_eph_self_energy_r(Gl0, Gg0)
        del Gl0, Gg0
        if self.device.type == 'cuda':
            torch.cuda.empty_cache()

        H_sys = self._build_H_sys(voltage)
        E_complex = (self.E_grid + 1j * ETA).to(self.cdtype)
        A = E_complex[:, None, None] * self.eye_sys[None] \
            - H_sys[None] - Sigma_L - Sigma_R - Sig_ph_r
        del Sig_ph_r
        Gr = torch.linalg.solve(A, self.eye_sys[None].expand(self.NE, -1, -1))
        del A
        Ga = Gr.conj().transpose(-1, -2)

        Gr_GamR_Ga = Gr @ (Gam_R @ Ga)
        T_array = torch.einsum('kij, kji -> k', Gam_L, Gr_GamR_Ga).real

        mu_L = +voltage / 2.0
        mu_R = -voltage / 2.0
        fL = self._fermi_batch(self.E_grid, mu_L)
        fR = self._fermi_batch(self.E_grid, mu_R)
        return T_array, fL, fR

    @staticmethod
    def _integrate_I_and_F(T_array, fL, fR, dE):
        """
        Buttiker-Lesovik integrals (returned in arbitrary units; the e^2/h
        prefactor is dropped since only the F = S/|I| ratio is reported):
            I = sum_E T(E) [f_L - f_R] dE
            S = sum_E { T(E) [f_L(1 - f_L) + f_R(1 - f_R)]
                       + T(E)(1 - T(E)) (f_L - f_R)^2 } dE
            F = S / |I|
        """
        diff      = fL - fR
        I_int     = (T_array * diff).sum() * dE
        thermal   = T_array * (fL * (1 - fL) + fR * (1 - fR))
        partition = T_array * (1.0 - T_array) * diff**2
        S_int     = (thermal + partition).sum() * dE

        I = float(I_int.item())
        S = float(S_int.item())
        F = S / abs(I) if abs(I) > 1e-12 else 0.0
        return I, F

    # ------------------------------------------------------------------
    def scan_voltage(self):
        out = {
            'V':      self.V_grid.copy(),
            'I_el':   np.zeros(self.NV),
            'F_el':   np.zeros(self.NV),
            'I_eph':  np.zeros(self.NV),
            'F_eph':  np.zeros(self.NV),
        }

        for iv, V in enumerate(self.V_grid):
            T_el, fL, fR = self.compute_transmission_elastic(float(V))
            I_el, F_el   = self._integrate_I_and_F(T_el, fL, fR, self.dE)
            del T_el

            T_eph, fL, fR = self.compute_transmission_with_eph(float(V))
            I_eph, F_eph  = self._integrate_I_and_F(T_eph, fL, fR, self.dE)
            del T_eph, fL, fR

            out['I_el'][iv]  = I_el
            out['F_el'][iv]  = F_el
            out['I_eph'][iv] = I_eph
            out['F_eph'][iv] = F_eph

            if self.device.type == 'cuda':
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()

        return out


# ==========================================================================
# Entry point
# ==========================================================================
def main():
    H_wire_base = load_wannier_hr('Au_chain_10_hr.dat', expected_norb=DIM_WIRE)
    M_eph_array, omegas, n_bose, epc_idx = load_epc_modes(
        'EPC_Matrix_Final_eV.npy', n_top=None,
    )

    t_map_orbital = calculate_tmatrix_orbital()
    t_map_spinor  = expand_to_spinor(t_map_orbital)

    T_vac_orbital = -0.08 * np.eye(N_ORB_NOSPIN, dtype=complex)
    T_vac_spinor  = expand_to_spinor(T_vac_orbital)

    lead_L = make_lead_system_kwant(direction=-1)
    lead_R = make_lead_system_kwant(direction=+1)

    V_grid   = np.linspace(1.0, 2.0, 150)
    energies = np.linspace(-4.0, 4.0, 600)

    solver = FanoSolverGPU(
        H_wire_base, M_eph_array, omegas, n_bose,
        lead_L, lead_R, t_map_spinor, T_vac_spinor,
        V_grid, energies,
    )

    res = solver.scan_voltage()

    np.savez_compressed(
        'figure5_MIM_fano_data.npz',
        V_bias_V          = res['V'],
        I_elastic_arb     = res['I_el'],
        Fano_elastic      = res['F_el'],
        I_with_eph_arb    = res['I_eph'],
        Fano_with_eph     = res['F_eph'],
        E_grid_eV         = energies,
        epc_mode_indices  = np.array(epc_idx, dtype=int),
        epc_mode_omega_eV = np.array(omegas),
    )


if __name__ == '__main__':
    main()