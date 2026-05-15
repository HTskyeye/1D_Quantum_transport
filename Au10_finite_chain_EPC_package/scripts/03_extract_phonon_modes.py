import numpy as np

def extract_eig_data(eig_file, output_file='phonon_modes_Au10_gamma.npz'):
    freqs = []
    eigenvecs = []
    current_vec = []

    print(f">>> 正在读取物理修正后的本征矢文件: {eig_file} ...")
    with open(eig_file, 'r') as f:
        lines = f.readlines()

    for line in lines:

        if "freq" in line and "cm-1" in line:
            if current_vec:
                eigenvecs.append(current_vec)
                current_vec = []

            parts = line.split('=')
            cm1_str = parts[-1].replace('[cm-1]', '').strip()
            freqs.append(float(cm1_str))

        elif line.strip().startswith('('):
            nums = line.replace('(', '').replace(')', '').split()

            if len(nums) == 6:
                rx, ix, ry, iy, rz, iz = map(float, nums)
                current_vec.append([rx + 1j*ix, ry + 1j*iy, rz + 1j*iz])

    if current_vec:
        eigenvecs.append(current_vec)

    freqs = np.array(freqs)
    eigenvecs = np.array(eigenvecs)

    print(f"\n[解析成功]")
    print(f"共提取到 {len(freqs)} 个振动模式。")
    print(f"频率数组维度: {freqs.shape}")
    print(f"本征矢矩阵维度: {eigenvecs.shape} (模式数, 原子数, 3 个方向)")

    np.savez(output_file, freqs_cm1=freqs, eigenvectors=eigenvecs)
    print(f">>> 全新物理数据已更新并保存至: {output_file}")

extract_eig_data('dynmat.eig')
