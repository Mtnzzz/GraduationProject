import numpy as np
from numba import njit


@njit(cache=True)
def dd_loop_carrier_sync_fast(rx_signal, constellation, K1, K2, pilot_symbols=None):
    N = len(rx_signal)
    M = len(constellation)
    corrected_signal = np.empty(N, dtype=np.complex128)
    phase_est = np.empty(N, dtype=np.float64)
    freq_est = np.empty(N, dtype=np.float64)

    phi = 0.0
    freq = 0.0
    alpha = 2.0

    num_pilots = len(pilot_symbols) if pilot_symbols is not None else 0

    for n in range(N):
        # 1. 相位补偿
        correction = np.cos(phi) - 1j * np.sin(phi)  # 比 exp 快
        corrected = rx_signal[n] * correction
        corrected_signal[n] = corrected

        # 2. 判决
        if n < num_pilots:
            decided = pilot_symbols[n]
            weight = 1.0
        else:
            # 手动找最近星座点 (避免 numpy 函数调用开销)
            min_dist_sq = 1e30
            decided = constellation[0]
            for m in range(M):
                diff = corrected - constellation[m]
                d = diff.real * diff.real + diff.imag * diff.imag
                if d < min_dist_sq:
                    min_dist_sq = d
                    decided = constellation[m]
            weight = np.exp(-alpha * min_dist_sq)

        # 3. 鉴相 (手动计算 angle, 避免函数调用)
        product = corrected * np.conj(decided)
        phase_error = weight * np.arctan2(product.imag, product.real)

        # 4. 环路滤波
        freq = freq + K2 * phase_error
        phi = phi + K1 * phase_error + freq

        phase_est[n] = phi
        freq_est[n] = freq

    return corrected_signal, phase_est, freq_est


def dd_loop_carrier_sync(rx_signal, constellation, K1, K2, pilot_symbols=None):
    """包装函数，处理 None 参数"""
    rx = np.asarray(rx_signal, dtype=np.complex128).ravel()
    const = np.asarray(constellation, dtype=np.complex128).ravel()

    if pilot_symbols is None:
        pilots = np.empty(0, dtype=np.complex128)
    else:
        pilots = np.asarray(pilot_symbols, dtype=np.complex128).ravel()

    return dd_loop_carrier_sync_fast(rx, const, K1, K2, pilots)
