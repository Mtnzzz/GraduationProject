# dd_loop.py — DD 环载波同步 (通用版)
import numpy as np
from numba import njit


@njit(cache=True)
def dd_loop_carrier_sync_fast(rx_signal, constellation, K1, K2,
                               pilot_symbols, alpha):
    N = len(rx_signal)
    M = len(constellation)
    corrected_signal = np.empty(N, dtype=np.complex128)
    phase_est = np.empty(N, dtype=np.float64)
    freq_est = np.empty(N, dtype=np.float64)

    phi = 0.0
    freq = 0.0

    num_pilots = len(pilot_symbols)

    for n in range(N):
        correction = np.cos(phi) - 1j * np.sin(phi)
        corrected = rx_signal[n] * correction
        corrected_signal[n] = corrected

        if n < num_pilots:
            decided = pilot_symbols[n]
            weight = 1.0
        else:
            min_dist_sq = 1e30
            decided = constellation[0]
            for m in range(M):
                diff = corrected - constellation[m]
                d = diff.real * diff.real + diff.imag * diff.imag
                if d < min_dist_sq:
                    min_dist_sq = d
                    decided = constellation[m]
            weight = np.exp(-alpha * min_dist_sq)     # ★ 使用传入的 alpha

        product = corrected * np.conj(decided)
        phase_error = weight * np.arctan2(product.imag, product.real)

        freq = freq + K2 * phase_error
        phi = phi + K1 * phase_error + freq

        phase_est[n] = phi
        freq_est[n] = freq

    return corrected_signal, phase_est, freq_est


def dd_loop_carrier_sync(rx_signal, constellation, K1, K2,
                          pilot_symbols=None, alpha=2.0):
    """
    包装函数

    参数:
        alpha : 软判决抑制因子, 高阶 QAM 建议减小 (见 get_recommended_params)
    """
    rx = np.asarray(rx_signal, dtype=np.complex128).ravel()
    const = np.asarray(constellation, dtype=np.complex128).ravel()

    if pilot_symbols is None:
        pilots = np.empty(0, dtype=np.complex128)
    else:
        pilots = np.asarray(pilot_symbols, dtype=np.complex128).ravel()

    return dd_loop_carrier_sync_fast(rx, const, K1, K2, pilots, float(alpha))