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

def mobility_6d_channel(mod_sym, fs, fc, snr_db, rng=None):

    if rng is None:
        rng = np.random.default_rng()

    N = len(mod_sym)
    t = np.arange(N) / fs
    c = 3e8

    # ---------- 环境与运动参数 ----------
    K_rice  = 5
    eta_GR  = 0.3
    eta_SC  = 1.0 - eta_GR          # 论文式(2): eta_GR + eta_SC = 1
    N_sc    = 6                     # 散射体数量

    pos_uav0   = np.array([0.0,   0.0, 50.0])
    v_uav      = np.array([20.0,  0.0,  0.0])
    pos_car    = np.array([100.0, 20.0, 0.0])
    v_car      = np.array([15.0,  0.0,  0.0])
    r_ant0     = np.array([0.0,   0.5, -0.2])   # 论文 Table 2

    # 角速度向量（全局坐标系，对应论文 roll/pitch/yaw 组合）
    omega = np.array([0.2, 0.1, 0.05])           # 单位 rad/s

    # ---------- 向量化：预计算所有时刻的姿态角 ----------
    roll  =  0.1  * np.sin(2 * np.pi * 0.5 * t)
    pitch =  0.05 * np.cos(2 * np.pi * 0.3 * t)
    yaw   =  0.05 * t

    # 批量旋转矩阵 shape: (N, 3, 3)
    def batch_rotation(roll, pitch, yaw):
        cr, sr = np.cos(roll),  np.sin(roll)
        cp, sp = np.cos(pitch), np.sin(pitch)
        cy, sy = np.cos(yaw),   np.sin(yaw)
        R = np.zeros((len(roll), 3, 3))
        R[:, 0, 0] =  cy * cp
        R[:, 0, 1] =  cy * sp * sr - sy * cr
        R[:, 0, 2] =  cy * sp * cr + sy * sr
        R[:, 1, 0] =  sy * cp
        R[:, 1, 1] =  sy * sp * sr + cy * cr
        R[:, 1, 2] =  sy * sp * cr - cy * sr
        R[:, 2, 0] = -sp
        R[:, 2, 1] =  cp * sr
        R[:, 2, 2] =  cp * cr
        return R

    Rp = batch_rotation(roll, pitch, yaw)   # (N, 3, 3)

    # 旋转后天线位置偏移 shape: (N, 3)
    r_ant_rot = (Rp @ r_ant0)               # (N, 3)

    # 天线瞬时绝对位置与速度
    pos_ant = pos_uav0 + np.outer(t, v_uav) + r_ant_rot          # (N, 3)
    v_ant   = v_uav + np.cross(omega, r_ant_rot)                  # (N, 3)

    # ---------- LoS 路径多普勒 ----------
    vec_los  = pos_car - pos_ant                                   # (N, 3)
    dist_los = np.linalg.norm(vec_los, axis=1, keepdims=True)
    dir_los  = vec_los / dist_los
    fd_los   = (fc / c) * np.sum((v_ant - v_car) * dir_los, axis=1)  # (N,)

    # ---------- GR 路径多普勒（修复：镜像天线速度 z 取反）----------
    pos_mirror = pos_ant * np.array([1.0, 1.0, -1.0])            # (N, 3)
    # 修复点：镜像速度 z 分量取反，对应论文式(10)的变换 (1,1,-1)
    v_mirror   = v_ant   * np.array([1.0, 1.0, -1.0])            # (N, 3)
    vec_gr     = pos_car - pos_mirror
    dist_gr    = np.linalg.norm(vec_gr, axis=1, keepdims=True)
    dir_gr     = vec_gr / dist_gr
    fd_gr      = (fc / c) * np.sum((v_mirror - v_car) * dir_gr, axis=1)

    # ---------- SC 路径（修复：补充缺失的散射体分量）----------
    # 在车辆为中心的半球内随机生成散射体，半径 2~50 m（论文 Section 5.2）
    sc_r     = rng.uniform(2, 50,   N_sc)
    sc_theta = rng.uniform(0, np.pi/2, N_sc)   # 仰角 [0, π/2]（半球）
    sc_phi   = rng.uniform(0, 2*np.pi, N_sc)

    pos_sc = pos_car + np.column_stack([
        sc_r * np.sin(sc_theta) * np.cos(sc_phi),
        sc_r * np.sin(sc_theta) * np.sin(sc_phi),
        sc_r * np.cos(sc_theta),
    ])                                                              # (N_sc, 3)

    # 散射体速度：随机方向，速度幅度 0~8 m/s（参考论文 Section 5.1）
    sc_speed = rng.uniform(0, 8, N_sc)
    sc_vdir  = rng.standard_normal((N_sc, 3))
    sc_vdir /= np.linalg.norm(sc_vdir, axis=1, keepdims=True)
    v_sc     = sc_vdir * sc_speed[:, None]                         # (N_sc, 3)

    # 每个散射体的瞬时位置 (N_sc, N, 3)
    pos_sc_t = pos_sc[:, None, :] + v_sc[:, None, :] * t[None, :, None]

    # SC 路径多普勒：Tx→SC 段 + SC→Rx 段（论文式(20)/(24)）
    h_sc = np.zeros(N, dtype=complex)
    sc_gain = np.sqrt(eta_SC / (K_rice + 1)) / N_sc

    for n in range(N_sc):
        # Tx → SC
        vec_t2s  = pos_sc_t[n] - pos_ant                          # (N, 3)
        dist_t2s = np.linalg.norm(vec_t2s, axis=1, keepdims=True)
        dir_t2s  = vec_t2s / dist_t2s
        fd_t2s   = (fc / c) * np.sum(
            (v_ant - v_sc[n]) * dir_t2s, axis=1)

        # SC → Rx
        vec_s2r  = pos_car - pos_sc_t[n]                          # (N, 3)
        dist_s2r = np.linalg.norm(vec_s2r, axis=1, keepdims=True)
        dir_s2r  = vec_s2r / dist_s2r
        fd_s2r   = (fc / c) * np.sum(
            (v_sc[n] - v_car) * dir_s2r, axis=1)

        fd_sc_n  = fd_t2s + fd_s2r
        phi_sc_n = 2 * np.pi * np.cumsum(fd_sc_n) / fs
        init_phase = rng.uniform(0, 2 * np.pi)                    # 论文式(4)(5)随机初相
        h_sc += sc_gain * np.exp(1j * (phi_sc_n + init_phase))

    # ---------- 多径合成（论文式(2)）----------
    phi_los = 2 * np.pi * np.cumsum(fd_los) / fs
    phi_gr  = 2 * np.pi * np.cumsum(fd_gr)  / fs

    h_los = np.sqrt(K_rice  / (K_rice + 1)) * np.exp(1j * phi_los)
    h_gr  = np.sqrt(eta_GR  / (K_rice + 1)) * np.exp(1j * phi_gr)

    h_total = h_los + h_gr + h_sc

    # ---------- 归一化 + AWGN ----------
    h_total   /= np.sqrt(np.mean(np.abs(h_total) ** 2))
    faded_sym  = mod_sym * h_total

    sig_power  = np.mean(np.abs(faded_sym) ** 2)
    noise_power = sig_power / (10 ** (snr_db / 10))
    noise = np.sqrt(noise_power / 2) * (
        rng.standard_normal(N) + 1j * rng.standard_normal(N)
    )

    return faded_sym + noise
