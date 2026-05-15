import numpy as np
from scipy.io import FortranFile
from scipy.fft import ifftn
import time
import os
import gc

nr1, nr2, nr3 = 144, 144, 432
nat = 10
nmodes = 3 * nat
N_grid = nr1 * nr2 * nr3

wfc_dat_file = 'tmp/Au_chain_10.save/wfc1.dat'
dvscf_file = 'dvscf_grid_Au10_gamma.npz'
u_mat_file = 'Au10_finite_chain_wannier_u.mat'
u_dis_file = 'Au10_finite_chain_wannier_u_dis.mat'
output_file = 'deformation_potential_cartesian_Ry_per_Bohr.npy'

print(">>> [1/4] 启动参数与局域化旋转矩阵解析...")

def get_total_u_matrix():

    with open(u_mat_file, 'r') as f:
        lines = f.readlines()
    header_u = lines[1].split()
    nwann = int(header_u[1])
    data = [float(p[0]) + 1j * float(p[1]) for line in lines[3:] if len(p:=line.split()) == 2]
    U = np.array(data).reshape((nwann, nwann), order='F')

    if os.path.exists(u_dis_file):
        print(f">> 探测到纠缠能带文件 {u_dis_file}，正在融合矩阵...")
        with open(u_dis_file, 'r') as f:
            lines_dis = f.readlines()
        header_dis = lines_dis[1].split()
        nwann_dis = int(header_dis[1])
        nbnd_dis = int(header_dis[2])

        data_dis = [float(p[0]) + 1j * float(p[1]) for line in lines_dis[3:] if len(p:=line.split()) == 2]
        U_dis = np.array(data_dis).reshape((nbnd_dis, nwann_dis), order='F')
        U_total = U_dis @ U
        return U_total, nbnd_dis, nwann_dis
    else:
        return U, nwann, nwann

U_matrix, num_bands_u, num_wann_u = get_total_u_matrix()
print(f">> 最终投影矩阵维度: {U_matrix.shape} (nbnd={num_bands_u} x nwann={num_wann_u})")

def get_wannier_grids():

    print("\n>>> [2/4] 解析 Fortran 顺序二进制文件 wfc1.dat ...")
    f = FortranFile(wfc_dat_file, 'r')

    _ = f.read_record(np.uint8)

    rec2 = f.read_ints(np.int32)
    ngw, igwx, npol, nbnd_wfc = rec2[0], rec2[1], rec2[2], rec2[3]
    print(f">> 成功提取波函数参数: G矢量数(ngw)={ngw}, 旋量数(npol)={npol}, 能带数(nbnd)={nbnd_wfc}")

    if nbnd_wfc != num_bands_u:
        raise ValueError(f"能带数不匹配！wfc1.dat有{nbnd_wfc}条，而U矩阵需要{num_bands_u}条")

    _ = f.read_record(np.float64)

    print(">> 正在提取 Miller Indices...")
    mill_flat = f.read_ints(np.int32)
    mill = mill_flat.reshape((3, ngw), order='F').T

    print(">> 正在逐条提取波函数旋量系数 (消耗约7GB内存，请稍候)...")
    evc_up = np.zeros((nbnd_wfc, ngw), dtype=np.complex128)
    evc_dn = np.zeros((nbnd_wfc, ngw), dtype=np.complex128)

    for i in range(nbnd_wfc):
        band_data = f.read_record(np.complex128)

        evc_up[i, :] = band_data[0:ngw]
        evc_dn[i, :] = band_data[ngw:2*ngw]

    f.close()
    print(">> 文件读取完成！")

    evc_up = evc_up.T
    evc_dn = evc_dn.T

    print("\n>>> [3/4] 开始执行 Wannier 投影与高维 IFFT 变换...")
    W_grids_up = np.zeros((num_wann_u, N_grid), dtype=np.complex128)
    W_grids_dn = np.zeros((num_wann_u, N_grid), dtype=np.complex128)

    idx1 = mill[:, 0] % nr1
    idx2 = mill[:, 1] % nr2
    idx3 = mill[:, 2] % nr3

    for i in range(num_wann_u):

        c_G_up = evc_up @ U_matrix[:, i]
        c_G_dn = evc_dn @ U_matrix[:, i]

        grid_up = np.zeros((nr1, nr2, nr3), dtype=np.complex128)
        grid_up[idx1, idx2, idx3] = c_G_up
        W_grids_up[i] = ifftn(grid_up).flatten()

        grid_dn = np.zeros((nr1, nr2, nr3), dtype=np.complex128)
        grid_dn[idx1, idx2, idx3] = c_G_dn
        W_grids_dn[i] = ifftn(grid_dn).flatten()

        if (i+1) % 20 == 0 or (i+1) == num_wann_u:
            print(f"    进度: {i+1} / {num_wann_u} 个 Wannier 实空间轨道构建完毕")

    print("\n[内存管理] 正在释放原始波函数占据的 7GB 内存以防止崩溃...")
    del evc_up, evc_dn, mill_flat, mill
    gc.collect()

    return W_grids_up, W_grids_dn

start_time = time.time()
W_up, W_dn = get_wannier_grids()

print(f"\n>>> [4/4] 加载微扰势 dvscf 并启动重叠积分... (总网格点: {N_grid})")

dvscf_data = np.load(dvscf_file)['dvscf']
M_final = np.zeros((nmodes, num_wann_u, num_wann_u), dtype=np.complex128)

for lam in range(nmodes):
    dV_flat = dvscf_data[lam].flatten()

    temp_up = W_up * dV_flat
    temp_dn = W_dn * dV_flat

    M_lam_up = np.conj(W_up) @ temp_up.T
    M_lam_dn = np.conj(W_dn) @ temp_dn.T

    M_final[lam] = (M_lam_up + M_lam_dn) * N_grid

    print(f"    模式 {lam+1}/{nmodes} 电声耦合矩阵元积分完毕")

np.save(output_file, M_final)
print(f"\n=======================================================")
print(f" [任务圆满完成] 总耗时: {time.time() - start_time:.2f} 秒")
print(f" 核心物理产物已保存: {output_file}")
print(f" 矩阵维度: {M_final.shape} (模式数 x 轨道数 x 轨道数)")
print(f"=======================================================")
