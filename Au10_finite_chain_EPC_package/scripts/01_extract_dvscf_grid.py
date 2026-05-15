import numpy as np
import time

nr1, nr2, nr3 = 144, 144, 432
nat = 10
nmodes = 3 * nat
dvscf_file = 'tmp/_ph0/Au_chain_10.dvscf1'
output_file = 'dvscf_grid_Au10_gamma.npz'

grid_size = nr1 * nr2 * nr3
total_complex_points = grid_size * nmodes

print(f"正在读取 {dvscf_file} ...")
print(f"预计读取 {total_complex_points} 个复数 (约 3.3 GB 内存)...")

start_time = time.time()

try:

    raw_data = np.fromfile(dvscf_file, dtype=np.complex128)

    if len(raw_data) != total_complex_points:
        raise ValueError(f"读取到的点数 {len(raw_data)} 与预期 {total_complex_points} 不符！")

    print("读取完成，正在重塑矩阵维度 (Reshape)...")

    dvscf_data = raw_data.reshape((nr1, nr2, nr3, nmodes), order='F').transpose(3, 0, 1, 2)

    print("重塑完成，正在压缩并保存为 .npz 文件...")
    np.savez(output_file, dvscf=dvscf_data)

    end_time = time.time()
    print(f"\n大功告成！耗时: {end_time - start_time:.2f} 秒")
    print(f"最终微扰势矩阵形状: {dvscf_data.shape} -> 保存至 {output_file}")

except Exception as e:
    print(f"发生错误: {e}")
