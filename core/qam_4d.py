# qam_4d.py — 4D QAM 调制解调模块 (支持大星座)

import numpy as np
from collections import deque
from .qam import generate_qam, get_min_distance as get_min_distance_2d

# 超过此阈值使用结构化映射, 否则使用贪心优化
_OPTIMIZE_THRESHOLD = 2048


# ==============================================================
#  4D 星座图生成 (入口)
# ==============================================================
def generate_qam_4d(M_2d, mode="sp"):
    """
    生成 4D QAM 星座图

    参数:
        M_2d : 基础 2D QAM 阶数 (4, 16, 64, 256, ...)
        mode : 'cartesian' 或 'sp'

    返回:
        constellation_2d, bit_table_2d, pairs,
        bit_table_4d, k_2d, k_4d
    """
    constellation_2d, bit_table_2d, k_2d = generate_qam(M_2d)

    if mode == "cartesian":
        pairs, bit_table_4d, k_4d = _build_cartesian_4d(M_2d, k_2d, bit_table_2d)
    elif mode == "sp":
        pairs, bit_table_4d, k_4d = _build_sp_4d(M_2d, k_2d, constellation_2d)
    else:
        raise ValueError(f"未知模式: {mode}")

    return (constellation_2d, bit_table_2d, pairs, bit_table_4d, k_2d, k_4d)


# ==============================================================
#  Cartesian 4D (不变, 本身就是 O(M_2d²))
# ==============================================================
def _build_cartesian_4d(M_2d, k_2d, bit_table_2d):
    M_4d = M_2d * M_2d
    k_4d = 2 * k_2d

    pairs = np.zeros((M_4d, 2), dtype=np.int32)
    bit_table_4d = np.zeros((M_4d, k_4d), dtype=np.int32)

    idx = 0
    for i in range(M_2d):
        for j in range(M_2d):
            pairs[idx] = [i, j]
            bit_table_4d[idx, :k_2d] = bit_table_2d[i]
            bit_table_4d[idx, k_2d:] = bit_table_2d[j]
            idx += 1

    return pairs, bit_table_4d, k_4d


# ==============================================================
#  SP 4D — 奇偶校验辅助函数
# ==============================================================
def _compute_level_parity(constellation_2d, sqrtM):
    """计算每个 2D 星座点的 PAM 电平索引奇偶性"""
    M_2d = len(constellation_2d)
    norm = np.sqrt(np.mean(np.abs(constellation_2d) ** 2))
    level_parity = np.zeros(M_2d, dtype=np.int32)

    for idx in range(M_2d):
        s = constellation_2d[idx] * norm  # 去归一化
        I_level = int(round((s.real + (sqrtM - 1)) / 2))
        Q_level = int(round((s.imag + (sqrtM - 1)) / 2))
        level_parity[idx] = (I_level + Q_level) % 2

    return level_parity


# ==============================================================
#  ★ SP 4D 构建 — 自适应大小
# ==============================================================
def _build_sp_4d(M_2d, k_2d, constellation_2d):
    """
    Set-Partitioned 4D

    小星座 (M_4d ≤ _OPTIMIZE_THRESHOLD):  贪心 Gray 优化
    大星座 (M_4d > _OPTIMIZE_THRESHOLD):  结构化 Gray 映射, O(M_4d) 复杂度
    """
    sqrtM = int(np.sqrt(M_2d))
    k_4d = 2 * k_2d - 1

    # 1. 计算每个 2D 点的奇偶性
    level_parity = _compute_level_parity(constellation_2d, sqrtM)

    # 2. 分为 S0 (偶校验) 和 S1 (奇校验) 两个子集
    S0 = np.where(level_parity == 0)[0]
    S1 = np.where(level_parity == 1)[0]
    half_M = M_2d // 2
    assert len(S0) == half_M and len(S1) == half_M, (
        f"S0={len(S0)}, S1={len(S1)}, 期望各 {half_M}"
    )

    # 3. 构建有效对: S0×S0 ∪ S1×S1 (按子集分块排列)
    M_4d = 2 * half_M * half_M
    pairs = np.zeros((M_4d, 2), dtype=np.int32)

    idx = 0
    # 前半: S0 × S0
    for i in range(half_M):
        for j in range(half_M):
            pairs[idx] = [S0[i], S0[j]]
            idx += 1
    # 后半: S1 × S1
    for i in range(half_M):
        for j in range(half_M):
            pairs[idx] = [S1[i], S1[j]]
            idx += 1

    assert idx == M_4d

    # 4. 比特表: 根据大小选择策略
    if M_4d <= _OPTIMIZE_THRESHOLD:
        print(f"    [SP] M_4d={M_4d} ≤ {_OPTIMIZE_THRESHOLD}: 使用贪心 Gray 优化")
        bit_table_4d = np.zeros((M_4d, k_4d), dtype=np.int32)
        for i in range(M_4d):
            for b in range(k_4d):
                bit_table_4d[i, b] = (i >> (k_4d - 1 - b)) & 1
        bit_table_4d = _optimize_gray_4d(constellation_2d, pairs, bit_table_4d, k_4d)
    else:
        print(f"    [SP] M_4d={M_4d} > {_OPTIMIZE_THRESHOLD}: 使用结构化 Gray 映射")
        bit_table_4d = _structured_sp_bit_table(M_4d, k_4d, k_2d, half_M)

    return pairs, bit_table_4d, k_4d


# ==============================================================
#  ★ 结构化 SP 比特表 — O(M_4d)
# ==============================================================
def _structured_sp_bit_table(M_4d, k_4d, k_2d, half_M):
    """
    结构化 SP 比特分配 (线性复杂度):

    ┌─────────┬────────────────────┬────────────────────┐
    │ bit 0   │ bits 1..(k_2d-1)   │ bits k_2d..(k_4d-1)│
    │ 校验类  │ 子集内符号1 Gray码  │ 子集内符号2 Gray码  │
    │ 0→S0×S0 │                    │                    │
    │ 1→S1×S1 │                    │                    │
    └─────────┴────────────────────┴────────────────────┘
    """
    k_sub = k_2d - 1  # 子集内索引的比特数
    bit_table = np.zeros((M_4d, k_4d), dtype=np.int32)

    block_size = half_M * half_M  # 每个校验类的对数

    for idx in range(M_4d):
        if idx < block_size:
            parity_bit = 0
            sub_i = idx // half_M
            sub_j = idx % half_M
        else:
            parity_bit = 1
            local = idx - block_size
            sub_i = local // half_M
            sub_j = local % half_M

        # Gray 编码子集索引
        gray_i = sub_i ^ (sub_i >> 1)
        gray_j = sub_j ^ (sub_j >> 1)

        # 填入比特
        bit_table[idx, 0] = parity_bit
        for b in range(k_sub):
            bit_table[idx, 1 + b] = (gray_i >> (k_sub - 1 - b)) & 1
            bit_table[idx, 1 + k_sub + b] = (gray_j >> (k_sub - 1 - b)) & 1

    return bit_table


# ==============================================================
#  贪心 Gray 优化 (仅用于小星座)
# ==============================================================
def _optimize_gray_4d(constellation_2d, pairs, bit_table_4d, k_4d):
    """贪心 Gray 优化 — 仅在 M_4d ≤ _OPTIMIZE_THRESHOLD 时调用"""
    M_4d = len(pairs)

    # 计算 4D 最小距离
    d_min_4d = np.inf
    for i in range(M_4d):
        for j in range(i + 1, M_4d):
            d1 = abs(constellation_2d[pairs[i, 0]] - constellation_2d[pairs[j, 0]])
            d2 = abs(constellation_2d[pairs[i, 1]] - constellation_2d[pairs[j, 1]])
            d_4d = np.sqrt(d1**2 + d2**2)
            if d_4d < d_min_4d:
                d_min_4d = d_4d

    # 构建邻接表
    neighbors = [[] for _ in range(M_4d)]
    for i in range(M_4d):
        for j in range(i + 1, M_4d):
            d1 = abs(constellation_2d[pairs[i, 0]] - constellation_2d[pairs[j, 0]])
            d2 = abs(constellation_2d[pairs[i, 1]] - constellation_2d[pairs[j, 1]])
            d_4d = np.sqrt(d1**2 + d2**2)
            if abs(d_4d - d_min_4d) < 1e-6:
                neighbors[i].append(j)
                neighbors[j].append(i)

    # BFS 贪心分配
    assigned = np.zeros(M_4d, dtype=bool)
    used_codes = set()
    queue = deque()
    bit_table_opt = np.zeros_like(bit_table_4d)

    assigned[0] = True
    used_codes.add(0)
    queue.append(0)

    while queue:
        current = queue.popleft()
        current_code = 0
        for b in range(k_4d):
            current_code |= int(bit_table_opt[current, b]) << (k_4d - 1 - b)

        for nb in neighbors[current]:
            if assigned[nb]:
                continue
            found = False
            for bit_pos in range(k_4d):
                candidate = current_code ^ (1 << bit_pos)
                if candidate not in used_codes and candidate < M_4d:
                    for b in range(k_4d):
                        bit_table_opt[nb, b] = (candidate >> (k_4d - 1 - b)) & 1
                    used_codes.add(candidate)
                    assigned[nb] = True
                    queue.append(nb)
                    found = True
                    break
            if not found:
                for candidate in range(M_4d):
                    if candidate not in used_codes:
                        for b in range(k_4d):
                            bit_table_opt[nb, b] = (candidate >> (k_4d - 1 - b)) & 1
                        used_codes.add(candidate)
                        assigned[nb] = True
                        queue.append(nb)
                        break

    # 处理未连通的点
    for i in range(M_4d):
        if not assigned[i]:
            for candidate in range(M_4d):
                if candidate not in used_codes:
                    for b in range(k_4d):
                        bit_table_opt[i, b] = (candidate >> (k_4d - 1 - b)) & 1
                    used_codes.add(candidate)
                    assigned[i] = True
                    break

    return bit_table_opt


# ==============================================================
#  ★ 4D 信息查询 — 自适应复杂度
# ==============================================================
def get_4d_info(constellation_2d, pairs):
    """
    计算 4D 星座图关键指标

    小星座: O(M_4d²) 暴力搜索
    大星座: O(M_2d²) 解析计算
    """
    M_4d = len(pairs)
    M_2d = len(constellation_2d)

    # --- 平均功率 (向量化, O(M_4d)) ---
    pow1 = np.abs(constellation_2d[pairs[:, 0]]) ** 2
    pow2 = np.abs(constellation_2d[pairs[:, 1]]) ** 2
    avg_power = np.mean(pow1 + pow2) / 2

    # --- 最小 4D 距离 ---
    if M_4d <= 4096:
        # 暴力搜索 (小星座)
        d_min = np.inf
        for i in range(M_4d):
            for j in range(i + 1, M_4d):
                d1_sq = (
                    abs(constellation_2d[pairs[i, 0]] - constellation_2d[pairs[j, 0]])
                    ** 2
                )
                d2_sq = (
                    abs(constellation_2d[pairs[i, 1]] - constellation_2d[pairs[j, 1]])
                    ** 2
                )
                d_4d = np.sqrt(d1_sq + d2_sq)
                if d_4d < d_min:
                    d_min = d_4d
    else:
        # ★ 解析计算 (大星座)
        d_min_2d = get_min_distance_2d(constellation_2d)

        if M_4d < M_2d * M_2d:
            # SP 模式: d_min_4D = √2 × d_min_2D (理论值)
            d_min = np.sqrt(2) * d_min_2d
        else:
            # Cartesian: d_min_4D = d_min_2D
            d_min = d_min_2d

        # 采样验证 (随机抽 5000 对检查)
        n_sample = min(5000, M_4d * (M_4d - 1) // 2)
        rng = np.random.RandomState(0)
        d_min_sample = np.inf
        for _ in range(n_sample):
            i, j = rng.randint(0, M_4d, 2)
            if i == j:
                continue
            d1_sq = (
                abs(constellation_2d[pairs[i, 0]] - constellation_2d[pairs[j, 0]]) ** 2
            )
            d2_sq = (
                abs(constellation_2d[pairs[i, 1]] - constellation_2d[pairs[j, 1]]) ** 2
            )
            d_4d = np.sqrt(d1_sq + d2_sq)
            if d_4d < d_min_sample:
                d_min_sample = d_4d

        # 取解析值和采样值中较小的 (更保守)
        d_min = min(d_min, d_min_sample)

    return d_min, avg_power



# ==============================================================
#  4D 调制 — 修复版
# ==============================================================
def qam_4d_modulate(bits, constellation_2d, pairs, bit_table_4d, k_4d):
    """4D QAM 调制 → 输出 2D 符号序列
    
    ★ 修复: 通过 bit_table_4d 反向查找, 保证调制/解调映射一致
    """
    bits = np.asarray(bits, dtype=np.int32).ravel()

    remainder = len(bits) % k_4d
    if remainder != 0:
        bits = np.concatenate([bits, np.zeros(k_4d - remainder, dtype=np.int32)])

    bits_matrix = bits.reshape(-1, k_4d)
    weights = (2 ** np.arange(k_4d - 1, -1, -1)).astype(np.int32)
    bit_ints = bits_matrix @ weights                    # 比特 → 整数

    # ★ 反向查找: code_int → pair_index
    M_4d = len(pairs)
    table_ints = bit_table_4d @ weights                 # 每个 pair 对应的比特整数
    code_to_index = np.empty(M_4d, dtype=np.int32)      # M_4d == 2**k_4d
    code_to_index[table_ints] = np.arange(M_4d, dtype=np.int32)

    indices_4d = code_to_index[bit_ints]                # ← 一致映射

    pair_indices = pairs[indices_4d]
    sym1 = constellation_2d[pair_indices[:, 0]]
    sym2 = constellation_2d[pair_indices[:, 1]]

    symbols_2d = np.empty(2 * len(sym1), dtype=np.complex128)
    symbols_2d[0::2] = sym1
    symbols_2d[1::2] = sym2

    return symbols_2d


# ==============================================================
#  4D 硬判决解调 (不变)
# ==============================================================
def qam_4d_demodulate_hard(rx_symbols, constellation_2d, pairs, bit_table_4d, k_4d):
    rx = np.asarray(rx_symbols, dtype=np.complex128).ravel()
    # N_4d = len(rx) // 2

    r1 = rx[0::2]
    r2 = rx[1::2]

    s1_all = constellation_2d[pairs[:, 0]]
    s2_all = constellation_2d[pairs[:, 1]]

    dist1_sq = np.abs(r1[:, None] - s1_all[None, :]) ** 2
    dist2_sq = np.abs(r2[:, None] - s2_all[None, :]) ** 2
    dist_4d_sq = dist1_sq + dist2_sq

    indices = np.argmin(dist_4d_sq, axis=1)
    return bit_table_4d[indices].ravel()


# ==============================================================
#  4D 软判决 LLR 解调 (不变)
# ==============================================================
def qam_4d_demodulate_soft(
    rx_symbols, constellation_2d, pairs, bit_table_4d, noise_var, k_4d
):
    rx = np.asarray(rx_symbols, dtype=np.complex128).ravel()
    N_4d = len(rx) // 2

    r1 = rx[0::2]
    r2 = rx[1::2]

    s1_all = constellation_2d[pairs[:, 0]]
    s2_all = constellation_2d[pairs[:, 1]]

    dist_4d_sq = (
        np.abs(r1[:, None] - s1_all[None, :]) ** 2
        + np.abs(r2[:, None] - s2_all[None, :]) ** 2
    )

    bit_table = np.asarray(bit_table_4d, dtype=np.int32)
    idx0_list = [np.where(bit_table[:, b] == 0)[0] for b in range(k_4d)]
    idx1_list = [np.where(bit_table[:, b] == 1)[0] for b in range(k_4d)]

    llr = np.empty(N_4d * k_4d, dtype=np.float64)

    for b in range(k_4d):
        min_d0 = np.min(dist_4d_sq[:, idx0_list[b]], axis=1)
        min_d1 = np.min(dist_4d_sq[:, idx1_list[b]], axis=1)
        llr[b::k_4d] = (min_d1 - min_d0) / noise_var

    return llr


# ==============================================================
#  推荐参数
# ==============================================================
def get_recommended_params_4d(M_2d, mode="sp"):
    _TABLE = {
        (4, "sp"): dict(
            BnTs=0.020, pilot_len=50, alpha=2.0, snr_range=(0, 18, 2), snr_plot=6
        ),
        (4, "cartesian"): dict(
            BnTs=0.020, pilot_len=50, alpha=2.0, snr_range=(0, 20, 2), snr_plot=6
        ),
        (16, "sp"): dict(
            BnTs=0.015, pilot_len=100, alpha=2.0, snr_range=(4, 22, 2), snr_plot=12
        ),
        (16, "cartesian"): dict(
            BnTs=0.015, pilot_len=100, alpha=2.0, snr_range=(4, 24, 2), snr_plot=12
        ),
        (64, "sp"): dict(
            BnTs=0.010, pilot_len=200, alpha=1.5, snr_range=(10, 28, 2), snr_plot=18
        ),
        (64, "cartesian"): dict(
            BnTs=0.010, pilot_len=200, alpha=1.5, snr_range=(10, 30, 2), snr_plot=20
        ),
        (256, "sp"): dict(
            BnTs=0.005, pilot_len=400, alpha=1.0, snr_range=(18, 38, 2), snr_plot=28
        ),
        (256, "cartesian"): dict(
            BnTs=0.005, pilot_len=400, alpha=1.0, snr_range=(18, 40, 2), snr_plot=30
        ),
    }
    key = (M_2d, mode)
    if key in _TABLE:
        return _TABLE[key]

    from qam import get_recommended_params

    return get_recommended_params(M_2d)


# ==============================================================
#  验证
# ==============================================================
def verify_sp_distance_gain(M_2d):
    """验证 SP 的 √2 距离增益"""
    const_2d, _, _ = generate_qam(M_2d)
    d_min_2d = get_min_distance_2d(const_2d)

    _, _, pairs_c, _, _, _ = generate_qam_4d(M_2d, mode="cartesian")
    d_min_cart, _ = get_4d_info(const_2d, pairs_c)

    _, _, pairs_sp, _, _, _ = generate_qam_4d(M_2d, mode="sp")
    d_min_sp, _ = get_4d_info(const_2d, pairs_sp)

    gain = d_min_sp / d_min_cart
    print(f"  d_min_2D      = {d_min_2d:.4f}")
    print(f"  d_min_4D_cart = {d_min_cart:.4f}")
    print(f"  d_min_4D_SP   = {d_min_sp:.4f}")
    print(f"  SP 增益       = {gain:.4f} (理论 √2={np.sqrt(2):.4f})")
    return abs(gain - np.sqrt(2)) < 0.05


if __name__ == "__main__":
    for M_2d in [4, 16, 64, 256]:
        for mode in ["cartesian", "sp"]:
            print(f"\n{'=' * 55}")
            print(f"  4D-{M_2d}QAM ({mode})")
            print(f"{'=' * 55}")
            info = generate_qam_4d(M_2d, mode=mode)
            const_2d, bt_2d, pairs, bt_4d, k_2d, k_4d = info
            d_min_4d, avg_pow = get_4d_info(const_2d, pairs)
            print(f"  M_4d={len(pairs)}, k_4d={k_4d}")
            print(f"  d_min_4D={d_min_4d:.4f}, 功率={avg_pow:.4f}")

        print(f"\n  --- {M_2d}-QAM SP 增益验证 ---")
        verify_sp_distance_gain(M_2d)
