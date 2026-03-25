import numpy as np


def estimate_noise_variance(symbols, snr_db):
    """噪声方差估计"""
    sig_power = np.mean(np.abs(symbols) ** 2)
    return sig_power / (10 ** (snr_db / 10))


def awgn_channel(signal, snr_db):
    """AWGN 信道 (measured 模式)"""
    sig_power = np.mean(np.abs(signal) ** 2)
    noise_power = sig_power / (10 ** (snr_db / 10))
    noise = np.sqrt(noise_power / 2) * (
        np.random.randn(len(signal)) + 1j * np.random.randn(len(signal))
    )
    return signal + noise
