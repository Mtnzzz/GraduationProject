import numpy as np
from joblib import Parallel, delayed

from commpy.channelcoding import Trellis, conv_encode, viterbi_decode

from dd_loop import dd_loop_carrier_sync
from qam4 import qam4_modulate, qam4_demodulate_hard, qam4_demodulate_soft
from auxiliary_functions import estimate_noise_variance, awgn_channel
from plot_draw import plot_signal_comparison

# 全局参数
NUM_INFO_BITS = 2000
PHASE_OFFSET = np.deg2rad(35)
FREQ_OFFSET = 0.001

CONSTELLATION = np.array([-1 - 1j, -1 + 1j, +1 - 1j, +1 + 1j]) / np.sqrt(2)
BIT_TABLE = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.int32)

TRELLIS = Trellis(memory=np.array([6]), g_matrix=np.array([[0o171, 0o133]]))
TB_DEPTH = 35

# DD 环参数
BnTs = 0.02
ZETA = 0.707
Kp = 1.0
_theta = BnTs / (ZETA + 1 / (4 * ZETA))
K1 = 4 * ZETA * _theta / (1 + 2 * ZETA * _theta + _theta**2) / Kp
K2 = 4 * _theta**2 / (1 + 2 * ZETA * _theta + _theta**2) / Kp


def single_trial(snr_db, seed):
    """单次蒙特卡洛试验（可并行）"""
    rng = np.random.RandomState(seed)
    bits_tx = rng.randint(0, 2, NUM_INFO_BITS)

    # 编码 + 调制
    encoded = conv_encode(bits_tx, TRELLIS)
    mod_sym = qam4_modulate(encoded, CONSTELLATION)

    # 信道
    n_sym = np.arange(len(mod_sym))
    phase_vec = PHASE_OFFSET + 2 * np.pi * FREQ_OFFSET * n_sym
    rx_sym = awgn_channel(mod_sym * np.exp(1j * phase_vec), snr_db)

    # DD 环同步
    pilots = mod_sym[:50]
    corrected, _, _ = dd_loop_carrier_sync(
        rx_sym, CONSTELLATION, K1, K2, pilot_symbols=pilots
    )

    # 软解调 + Viterbi
    n_var = estimate_noise_variance(mod_sym, snr_db)
    llr = qam4_demodulate_soft(corrected, CONSTELLATION, BIT_TABLE, n_var)
    bits_dec = viterbi_decode(
        -llr, TRELLIS, TB_DEPTH, decoding_type="unquantized"
    ).astype(int)

    return int(np.sum(bits_tx != bits_dec[:NUM_INFO_BITS]))


def main():
    snr_db_range = np.arange(0, 22, 2)
    num_trials = 20
    # CPU 核心数，可根据实际调整
    n_jobs = -1  # -1 = 使用全部核心

    print("========== 预热 Numba JIT ==========")
    # 首次调用触发编译（之后不再重复）
    _ = dd_loop_carrier_sync(np.zeros(10, dtype=complex), CONSTELLATION, K1, K2)
    print("JIT 编译完成\n")

    print("==========单次运行绘图==========")
    print("正在生成对比图...")
    snr_plot = 6  # 选择一个能看到部分错误的 SNR
    rng = np.random.RandomState(42)
    bits_tx = rng.randint(0, 2, NUM_INFO_BITS)

    # 1. 编码
    encoded = conv_encode(bits_tx, TRELLIS)

    # 2. 调制 + 信道
    mod_sym = qam4_modulate(encoded, CONSTELLATION)
    n_sym = np.arange(len(mod_sym))
    phase_vec = PHASE_OFFSET + 2 * np.pi * FREQ_OFFSET * n_sym
    rx_sym = awgn_channel(mod_sym * np.exp(1j * phase_vec), snr_plot)

    # 3. 同步
    corrected, _, _ = dd_loop_carrier_sync(rx_sym, CONSTELLATION, K1, K2)

    # 4. 解调
    # 硬判决用于图(c)对比
    bits_rx_hard = qam4_demodulate_hard(corrected, CONSTELLATION, BIT_TABLE)
    # 软判决用于图(d)和译码
    n_var = estimate_noise_variance(mod_sym, snr_plot)
    llr = qam4_demodulate_soft(corrected, CONSTELLATION, BIT_TABLE, n_var)

    # 5. 译码
    bits_dec = viterbi_decode(
        -llr, TRELLIS, TB_DEPTH, decoding_type="unquantized"
    ).astype(int)

    # 6. 绘图
    plot_signal_comparison(bits_tx, encoded, bits_rx_hard, llr, bits_dec)

    print("==========单次绘图结束==========")

    print("========== BER vs SNR 并行仿真 ==========")
    ber_results = np.zeros(len(snr_db_range))

    for idx, snr_db in enumerate(snr_db_range):
        errors_list = Parallel(n_jobs=n_jobs, backend="loky")(
            delayed(single_trial)(snr_db, seed) for seed in range(num_trials)
        )
        total_errors = sum(errors_list)
        ber_results[idx] = total_errors / (NUM_INFO_BITS * num_trials)
        print(f"  SNR = {snr_db:2d} dB  |  BER = {ber_results[idx]:.2e}")
    print("==========仿真结束==========")


if __name__ == "__main__":
    main()
