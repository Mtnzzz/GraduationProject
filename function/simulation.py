import numpy as np
from commpy.channelcoding import conv_encode, viterbi_decode
from core.auxiliary_functions import estimate_noise_variance, mobility_6d_channel, awgn_channel
from core.dd_loop import dd_loop_carrier_sync
from .interface import (
    modulate,
    demodulate_hard,
    demodulate_soft,
)


# ==============================================================
#  单次试验
# ==============================================================
def single_trial(snr_db, seed, cfg):
    rng = np.random.RandomState(seed)
    bits_tx = rng.randint(0, 2, cfg["num_info_bits"])

    encoded = conv_encode(bits_tx, cfg["trellis"])

    # ★ 统一调制接口
    mod_sym = modulate(encoded, cfg)

    # 信道 (2D 符号序列, 4D 时长度是 2D 的两倍)
    n_sym = np.arange(len(mod_sym))
    phase_vec = cfg["phase_offset"] + 2 * np.pi * cfg["freq_offset"] * n_sym
    # rx_sym = mobility_6d_channel(
    #     mod_sym * np.exp(1j * phase_vec),   # 若仍需模拟额外频偏则保留
    #     fs=cfg["fs"],
    #     fc=cfg["fc"],
    #     snr_db=snr_db
    # )
    rx_sym = awgn_channel(
        mod_sym * np.exp(1j * phase_vec), 
        snr_db=snr_db
    )

    # DD 环同步 (逐 2D 符号, 不感知 4D)
    pilots = mod_sym[: cfg["pilot_len"]]
    corrected, _, _ = dd_loop_carrier_sync(
        rx_sym,
        cfg["constellation_2d"],
        cfg["K1"],
        cfg["K2"],
        pilot_symbols=pilots,
        alpha=cfg["alpha"],
    )

    # ★ 统一解调接口
    n_var = estimate_noise_variance(mod_sym, snr_db)
    llr = demodulate_soft(corrected, n_var, cfg)

    # 截断到编码长度
    llr = llr[: len(encoded)]

    bits_dec = viterbi_decode(
        -llr, cfg["trellis"], cfg["tb_depth"], decoding_type="unquantized"
    ).astype(int)

    return int(np.sum(bits_tx != bits_dec[: cfg["num_info_bits"]]))


# ==================== 单次绘图 ====================
def run_plot_case(cfg, seed=42):
    snr_plot = cfg["snr_plot"]

    rng = np.random.RandomState(seed)
    bits_tx = rng.randint(0, 2, cfg["num_info_bits"])
    encoded = conv_encode(bits_tx, cfg["trellis"])

    mod_sym = modulate(encoded, cfg)

    n_sym = np.arange(len(mod_sym))
    phase_vec = cfg["phase_offset"] + 2 * np.pi * cfg["freq_offset"] * n_sym
    rx_sym = mobility_6d_channel(
        mod_sym * np.exp(1j * phase_vec),
        fs=cfg["fs"],
        fc=cfg["fc"],
        snr_db=snr_plot
    )
    # 将原本的 mobility_6d_channel 替换为 awgn_channel
    # rx_sym = awgn_channel(
    #     mod_sym * np.exp(1j * phase_vec), 
    #     snr_db=snr_plot
    # )

    corrected, phase_log, freq_log = dd_loop_carrier_sync(
        rx_sym,
        cfg["constellation_2d"],
        cfg["K1"],
        cfg["K2"],
        pilot_symbols=mod_sym[: cfg["pilot_len"]],
        alpha=cfg["alpha"],
    )

    bits_rx_hard = demodulate_hard(corrected, cfg)
    n_var = estimate_noise_variance(mod_sym, snr_plot)
    llr = demodulate_soft(corrected, n_var, cfg)

    llr_trunc = llr[: len(encoded)]
    bits_rx_hard = bits_rx_hard[: len(encoded)]

    bits_dec = viterbi_decode(
        -llr_trunc, cfg["trellis"], cfg["tb_depth"], decoding_type="unquantized"
    ).astype(int)

    return {
        "bits_tx": bits_tx,
        "encoded": encoded,
        "mod_sym": mod_sym,
        "rx_sym": rx_sym,
        "corrected": corrected,
        "phase_log": phase_log,
        "freq_log": freq_log,
        "bits_rx_hard": bits_rx_hard,
        "llr_trunc": llr_trunc,
        "bits_dec": bits_dec,
    }
