# qam.py — 只需修改 qam_modulate 和 qam_demodulate_soft/hard

import numpy as np


# ==============================================================
#  星座图生成 (不变)
# ==============================================================
def _gray_inv(g):
    n = g
    mask = n >> 1
    while mask:
        n ^= mask
        mask >>= 1
    return n


def generate_qam(M):
    k = int(np.log2(M))
    assert 2**k == M, f"M={M} 必须是2的幂"
    assert k % 2 == 0, f"log2(M)={k} 必须是偶数"

    sqrtM = int(np.sqrt(M))
    k_half = k // 2

    constellation = np.zeros(M, dtype=np.complex128)
    bit_table = np.zeros((M, k), dtype=np.int32)

    for idx in range(M):
        for b in range(k):
            bit_table[idx, b] = (idx >> (k - 1 - b)) & 1

        i_bits = idx >> k_half
        q_bits = idx & ((1 << k_half) - 1)

        i_level = _gray_inv(i_bits)
        q_level = _gray_inv(q_bits)

        I = -(sqrtM - 1) + 2 * i_level
        Q = -(sqrtM - 1) + 2 * q_level

        constellation[idx] = I + 1j * Q

    norm = np.sqrt(np.mean(np.abs(constellation) ** 2))
    constellation /= norm

    return constellation, bit_table, k


def get_min_distance(constellation):
    M = len(constellation)
    d_min = np.inf
    for i in range(M):
        for j in range(i + 1, M):
            d = abs(constellation[i] - constellation[j])
            if d < d_min:
                d_min = d
    return d_min


# ==============================================================
#  ★ 修复: 通用调制 (自动补零)
# ==============================================================
def qam_modulate(bits, constellation, bits_per_symbol):
    """
    通用 M-QAM 调制 — 自动补零至 bits_per_symbol 的整数倍

    返回:
        symbols    : 调制后的符号序列
    """
    bits = np.asarray(bits, dtype=np.int32).ravel()
    k = bits_per_symbol
    original_len = len(bits)

    # ★ 关键修复: 补零对齐
    remainder = original_len % k
    if remainder != 0:
        pad_len = k - remainder
        bits = np.concatenate([bits, np.zeros(pad_len, dtype=np.int32)])

    bits_matrix = bits.reshape(-1, k)
    weights = (2 ** np.arange(k - 1, -1, -1)).astype(np.int32)
    indices = bits_matrix @ weights

    return constellation[indices]


# ==============================================================
#  ★ 修复: 通用硬判决解调
# ==============================================================
def qam_demodulate_hard(rx_signal, constellation, bit_table, bits_per_symbol):
    """
    通用 M-QAM 硬判决解调
    """
    rx = np.asarray(rx_signal, dtype=np.complex128).ravel()
    const = np.asarray(constellation).ravel()

    dist_sq = np.abs(rx[:, None] - const[None, :]) ** 2
    indices = np.argmin(dist_sq, axis=1)

    return bit_table[indices].ravel()


# ==============================================================
#  ★ 修复: 通用软判决 LLR 解调
# ==============================================================
def qam_demodulate_soft(
    rx_signal, constellation, bit_table, noise_var, bits_per_symbol
):
    """
    通用 M-QAM Max-Log-MAP 软判决 LLR
    """
    rx = np.asarray(rx_signal, dtype=np.complex128).ravel()
    const = np.asarray(constellation).ravel()
    bit_table = np.asarray(bit_table, dtype=np.int32)

    N = len(rx)
    k = bits_per_symbol

    dist_sq = np.abs(rx[:, None] - const[None, :]) ** 2

    idx0_list = [np.where(bit_table[:, b] == 0)[0] for b in range(k)]
    idx1_list = [np.where(bit_table[:, b] == 1)[0] for b in range(k)]

    llr = np.empty(N * k, dtype=np.float64)

    for b in range(k):
        min_dist0 = np.min(dist_sq[:, idx0_list[b]], axis=1)
        min_dist1 = np.min(dist_sq[:, idx1_list[b]], axis=1)
        llr[b::k] = (min_dist1 - min_dist0) / noise_var

    return llr


# ==============================================================
#  推荐参数
# ==============================================================
def get_recommended_params(M):
    _TABLE = {
        4: dict(BnTs=0.020, pilot_len=50, alpha=2.0, snr_range=(0, 20, 2), snr_plot=6),
        16: dict(
            BnTs=0.015, pilot_len=100, alpha=2.0, snr_range=(4, 24, 2), snr_plot=12
        ),
        64: dict(
            BnTs=0.010, pilot_len=200, alpha=1.5, snr_range=(10, 30, 2), snr_plot=20
        ),
        128: dict(
            BnTs=0.0065, pilot_len=320, alpha=1.2, snr_range=(14, 34, 2), snr_plot=24
        ),
        256: dict(
            BnTs=0.005, pilot_len=400, alpha=1.0, snr_range=(16, 38, 2), snr_plot=28
        ),
    }
    if M in _TABLE:
        return _TABLE[M]

    d_min_sq = 6.0 / (M - 1)
    d_min_sq_4qam = 2.0
    ratio = d_min_sq / d_min_sq_4qam
    BnTs = max(0.02 * ratio, 0.003)
    pilot_len = min(int(50 / np.sqrt(ratio)), 800)
    alpha = max(2.0 * np.sqrt(ratio), 0.5)
    snr_base = int(round(-10 * np.log10(d_min_sq) + 2))
    snr_range = (max(snr_base - 6, 0), snr_base + 16, 2)
    snr_plot = snr_base + 4
    return dict(
        BnTs=round(BnTs, 4),
        pilot_len=pilot_len,
        alpha=round(alpha, 2),
        snr_range=snr_range,
        snr_plot=snr_plot,
    )
