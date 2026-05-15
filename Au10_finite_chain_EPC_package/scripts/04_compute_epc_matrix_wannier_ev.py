import numpy as np

HBAR_J_S = 1.054571817e-34
AMU_TO_KG = 1.66053906660e-27
C_CM_TO_HZ = 29979245800

BOHR_RADIUS_M = 0.529177210903e-10
RY_TO_EV = 13.6056980659

MASS_AU_KG = 196.96657 * AMU_TO_KG

print(">>> 加载数据文件中...")

D_cart = np.load('deformation_potential_cartesian_Ry_per_Bohr.npy')

phonon_data = np.load('phonon_modes_Au10_gamma.npz')
freqs_cm1 = phonon_data['freqs_cm1']
eigenvecs = phonon_data['eigenvectors']

nmodes = len(freqs_cm1)
num_wann = D_cart.shape[1]

e_lambda = eigenvecs.reshape(nmodes, -1)

print(f"\n>>> 开始执行量纲转换并将摘要写入 TXT 日志...")

M_EPC = np.zeros((nmodes, num_wann, num_wann), dtype=np.complex128)

log_filename = 'epc_calculation_summary.log'

with open(log_filename, 'w', encoding='utf-8') as f_log:
    f_log.write("==============================================================\n")
    f_log.write("          电声耦合矩阵 (EPC) 计算汇总报告\n")
    f_log.write("==============================================================\n")
    f_log.write(f"Wannier 轨道总数: {num_wann}\n")
    f_log.write(f"声子模式总数: {nmodes}\n")
    f_log.write(f"计算单位转换: [Ry/Bohr] -> [eV]\n")
    f_log.write("-" * 62 + "\n")
    f_log.write(f"{'模式ID':^8} | {'频率(cm-1)':^12} | {'前置因子(prefactor)':^18} | {'状态':^10}\n")
    f_log.write("-" * 62 + "\n")

    for lam in range(nmodes):
        f_cm1 = freqs_cm1[lam]
        omega = 2 * np.pi * f_cm1 * C_CM_TO_HZ

        if abs(f_cm1) < 0.5:
            prefactor_ev = 0
            status = "声学零模"
        else:
            prefactor_m = np.sqrt(HBAR_J_S / (2 * MASS_AU_KG * np.complex128(omega)))
            prefactor_bohr = prefactor_m / BOHR_RADIUS_M
            prefactor_ev = prefactor_bohr * RY_TO_EV
            status = "正常" if f_cm1 > 0 else "虚频"

        M_mode_matrix = np.zeros((num_wann, num_wann), dtype=np.complex128)
        for cart_idx in range(30):
            M_mode_matrix += e_lambda[lam, cart_idx] * D_cart[cart_idx]

        M_EPC[lam] = prefactor_ev * M_mode_matrix

        pref_str = f"{prefactor_ev:.4e}" if isinstance(prefactor_ev, (float, int)) else f"{np.abs(prefactor_ev):.4e}j"
        f_log.write(f"{lam+1:^8} | {f_cm1:12.2f} | {pref_str:^18} | {status:^10}\n")
        print(f"  模式 {lam+1:2d}: {f_cm1:10.2f} cm-1 | 处理完成")

    f_log.write("-" * 62 + "\n")

output_npy = 'epc_matrix_wannier_eV.npy'
np.save(output_npy, M_EPC)

print(f"\n>>> 正在将三维矩阵高速导出为纯文本格式 (大约需要几秒钟)...")
output_txt_matrix = 'epc_matrix_wannier_eV.txt'

mode_idx, i_idx, j_idx = np.unravel_index(np.arange(M_EPC.size), M_EPC.shape)
out_data = np.column_stack((
    mode_idx + 1,
    i_idx + 1,
    j_idx + 1,
    M_EPC.flatten().real,
    M_EPC.flatten().imag
))

header_str = " mode  wann_i  wann_j        Re(M_eV)           Im(M_eV)"
np.savetxt(output_txt_matrix, out_data, fmt='%5d %7d %7d %18.10e %18.10e', header=header_str, comments='')

print(f"\n=======================================================")
print(f" [所有任务圆满完成]")
print(f" 1. 摘要日志已保存: {log_filename}")
print(f" 2. 二进制矩阵已保存: {output_npy} (加载最快，适合 Python)")
print(f" 3. 纯文本矩阵已保存: {output_txt_matrix} (适合跨语言/人工核对, 大约 35 MB)")
print(f"=======================================================")
