from core.qam import (
    qam_modulate,
    qam_demodulate_hard,
    qam_demodulate_soft,
)
from core.qam_4d import (
    qam_4d_modulate,
    qam_4d_demodulate_hard,
    qam_4d_demodulate_soft,
)


# ==============================================================
#  ★ 统一的调制/解调包装 (根据 dim 自动分发)
# ==============================================================
def modulate(encoded_bits, cfg):
    """调制: 2D 或 4D"""
    if cfg["dim"] == 2:
        return qam_modulate(
            encoded_bits, cfg["constellation_2d"], cfg["bits_per_symbol"]
        )
    else:
        return qam_4d_modulate(
            encoded_bits, cfg["constellation_2d"], cfg["pairs"], cfg["bit_table"],cfg["k_4d"]
        )


def demodulate_hard(rx_corrected, cfg):
    """硬判决解调: 2D 或 4D"""
    if cfg["dim"] == 2:
        return qam_demodulate_hard(
            rx_corrected,
            cfg["constellation_2d"],
            cfg["bit_table"],
            cfg["bits_per_symbol"],
        )
    else:
        return qam_4d_demodulate_hard(
            rx_corrected,
            cfg["constellation_2d"],
            cfg["pairs"],
            cfg["bit_table"],
            cfg["k_4d"],
        )


def demodulate_soft(rx_corrected, noise_var, cfg):
    """软判决 LLR 解调: 2D 或 4D"""
    if cfg["dim"] == 2:
        return qam_demodulate_soft(
            rx_corrected,
            cfg["constellation_2d"],
            cfg["bit_table"],
            noise_var,
            cfg["bits_per_symbol"],
        )
    else:
        return qam_4d_demodulate_soft(
            rx_corrected,
            cfg["constellation_2d"],
            cfg["pairs"],
            cfg["bit_table"],
            noise_var,
            cfg["k_4d"],
        )
