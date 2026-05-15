"""
=============================================================================
Figure 1 - Elastic resonant tunneling I-V of a 10Au-vacuum-10Au junction.
            Coherent transport only (no electron-phonon coupling).

Required input file:
    Au_chain_10_hr.dat   Wannier90 hr.dat for the isolated 10-atom Au chain
                         (180 spinor orbitals, includes SOC).

Output:
    figure1_iv_data.npz  V grid, elastic current I(V).
=============================================================================
"""

import os
os.environ["MKL_NUM_THREADS"]      = "1"
os.environ["OMP_NUM_THREADS"]      = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np
from joblib import Parallel, delayed
from scipy.constants import e as e_charge, h as h_planck
from scipy.linalg import solve as _solve

import kwant


# ---------- Constants ----------
RY_TO_EV = 13.6056980659
G0       = 2 * e_charge**2 / h_planck     # quantum of conductance
ETA      = 1e-3                            # small imaginary part for G^r (eV)
T_KT     = 10 * 8.617333e-5                         # kT (eV), ~10 K

N_ORB_NOSPIN     = 9                                 # s + 3p + 5d
N_ORB_SPINOR     = 2 * N_ORB_NOSPIN                  # 18
N_ATOMS_PER_WIRE = 10
DIM_WIRE         = N_ATOMS_PER_WIRE * N_ORB_SPINOR   # 180
DIM_SYS          = DIM_WIRE * 2                      # 360 (two wires)

LEAD_CELL_DIM_NOSPIN = 81                            # 3x3 = 9 atoms x 9 orbitals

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


# ==========================================================================
# Lead-cell to contact-atom projection map and spinor expansion
# ==========================================================================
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


t_map_orbital = calculate_tmatrix_orbital()      # (81, 9)
t_map_spinor  = expand_to_spinor(t_map_orbital)  # (162, 18)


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


def lead_selfenergy_spinor(lead, E):
    """Surface self-energy at energy E, expanded to spinor space (162 x 162)."""
    Sigma_orb = lead.selfenergy(E)
    return expand_to_spinor(Sigma_orb)


finalized_lead_L = make_lead_system_kwant(direction=-1)
finalized_lead_R = make_lead_system_kwant(direction=+1)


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


H_wire_base = load_wannier_hr('Au_chain_10_hr.dat', expected_norb=DIM_WIRE)


# ==========================================================================
# Vacuum coupling between the two wire tips
# ==========================================================================
T_vac_orbital = -0.1 * np.eye(N_ORB_NOSPIN, dtype=complex)
T_vac_spinor  = expand_to_spinor(T_vac_orbital)


def build_H_system(voltage):
    """Build the 360x360 biased two-wire spinor Hamiltonian."""
    H = np.zeros((DIM_SYS, DIM_SYS), dtype=complex)

    H[0:DIM_WIRE,        0:DIM_WIRE]       = H_wire_base + (voltage / 2) * np.eye(DIM_WIRE)
    H[DIM_WIRE:DIM_SYS,  DIM_WIRE:DIM_SYS] = H_wire_base - (voltage / 2) * np.eye(DIM_WIRE)

    s_L = DIM_WIRE - N_ORB_SPINOR
    s_R = DIM_WIRE
    H[s_L:s_L + N_ORB_SPINOR, s_R:s_R + N_ORB_SPINOR] = T_vac_spinor
    H[s_R:s_R + N_ORB_SPINOR, s_L:s_L + N_ORB_SPINOR] = T_vac_spinor.conj().T
    return H


# ==========================================================================
# NEGF elastic current at a single bias point
# ==========================================================================
def fermi_function(E, mu, kT=T_KT):
    if kT == 0:
        return (E <= mu).astype(np.float64)
    x = np.clip((E - mu) / kT, -700.0, 700.0)
    return 1.0 / (np.exp(x) + 1.0)


def solve_single_voltage_point(voltage, energies):
    """
    Elastic current at a given bias:
        I = (e/h) * integral T(E) [f_L(E) - f_R(E)] dE
    Return value in Amperes.
    """
    mu_L = +voltage / 2
    mu_R = -voltage / 2

    H_sys = build_H_system(voltage)
    N     = H_sys.shape[0]
    NE    = len(energies)
    n_block = N_ORB_SPINOR

    # Lead self-energies (162x162) at every energy point
    Sigma_L_raw = np.array([
        lead_selfenergy_spinor(finalized_lead_L, E - mu_L) for E in energies
    ])
    Sigma_R_raw = np.array([
        lead_selfenergy_spinor(finalized_lead_R, E - mu_R) for E in energies
    ])

    # Project onto the contact-atom spinor block (18x18): Sigma_eff = T^dagger Sigma T
    tH = t_map_spinor.conj().T
    Sigma_L_eff = tH @ Sigma_L_raw @ t_map_spinor
    Sigma_R_eff = tH @ Sigma_R_raw @ t_map_spinor

    fL = fermi_function(energies, mu_L, T_KT)
    fR = fermi_function(energies, mu_R, T_KT)
    df = fL - fR

    eyeN = np.eye(N, dtype=np.complex128)
    integrand = 0.0

    # We only need the upper-right (18 x 18) block of G^r,
    # so solve A X = B with B nonzero only in the last 18 rows.
    B = np.zeros((N, n_block), dtype=np.complex128)
    B[-n_block:, :] = np.eye(n_block, dtype=np.complex128)

    for k in range(NE):
        E = energies[k]

        Sigma = np.zeros((N, N), dtype=np.complex128)
        Sigma[:n_block,  :n_block]  = Sigma_L_eff[k]
        Sigma[-n_block:, -n_block:] = Sigma_R_eff[k]

        A = (E + 1j * ETA) * eyeN - H_sys - Sigma

        X = _solve(A, B, overwrite_a=True, overwrite_b=False, check_finite=False)
        Gr_LR = X[:n_block, :]
        Ga_RL = Gr_LR.conj().T

        SL = Sigma_L_eff[k]
        SR = Sigma_R_eff[k]
        GamL_blk = 1j * (SL - SL.conj().T)
        GamR_blk = 1j * (SR - SR.conj().T)

        T_E = np.trace(GamL_blk @ Gr_LR @ GamR_blk @ Ga_RL).real
        integrand += T_E * df[k]

    dE = energies[1] - energies[0]
    return float(integrand * dE * G0)


# ==========================================================================
# Bias scan
# ==========================================================================
def run_iv_scan(Vlist, energies, n_workers=2):
    if n_workers == 1:
        return np.array([solve_single_voltage_point(v, energies) for v in Vlist])
    return np.array(Parallel(n_jobs=n_workers, verbose=5)(
        delayed(solve_single_voltage_point)(v, energies) for v in Vlist
    ))


# ==========================================================================
# Entry point
# ==========================================================================
if __name__ == "__main__":
    energies = np.linspace(-3.0, 3.0, 600)
    Vlist    = np.linspace(0.01, 3.0, 120)

    I_el = run_iv_scan(Vlist, energies, n_workers=2)

    np.savez('figure1_iv_data.npz', V=Vlist, I_elastic=I_el)