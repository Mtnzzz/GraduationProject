import numpy as np


def qam4_modulate(bits, constellation):
    bits = np.asarray(bits, dtype=np.int32).ravel()
    indices = bits[0::2] * 2 + bits[1::2]
    return constellation[indices]


def qam4_demodulate_hard(rx_signal, constellation, bit_table):
    """硬判决解调"""
    rx = np.asarray(rx_signal, dtype=np.complex128).ravel()
    const = np.asarray(constellation, dtype=np.complex128).ravel()
    bit_table = np.asarray(bit_table, dtype=np.int32)

    # (N, M) 距离矩阵，一次算完
    # rx[:, None] 形状 (N,1), const[None,:] 形状 (1,M) → 广播
    dist_sq = np.abs(rx[:, None] - const[None, :]) ** 2
    indices = np.argmin(dist_sq, axis=1)  # (N,)

    # 直接用索引取比特表，然后展平
    mapped_bits = bit_table[indices]  # (N, 2)
    return mapped_bits.ravel()  # (2N,)


def qam4_demodulate_soft(rx_signal, constellation, bit_table, noise_var):
    """软判决 LLR 计算"""
    rx = np.asarray(rx_signal, dtype=np.complex128).ravel()
    const = np.asarray(constellation, dtype=np.complex128).ravel()
    bit_table = np.asarray(bit_table, dtype=np.int32)

    N = len(rx)

    # 距离矩阵 (N, M)
    dist_sq = np.abs(rx[:, None] - const[None, :]) ** 2

    # 预计算每个比特位为 0/1 的星座点索引
    llr = np.empty(N * 2, dtype=np.float64)

    for b in range(2):  # 只循环 2 次，不是 N 次
        idx0 = np.where(bit_table[:, b] == 0)[0]
        idx1 = np.where(bit_table[:, b] == 1)[0]

        min_dist0 = np.min(dist_sq[:, idx0], axis=1)  # (N,)
        min_dist1 = np.min(dist_sq[:, idx1], axis=1)  # (N,)

        llr[b::2] = (min_dist1 - min_dist0) / noise_var

    return llr
