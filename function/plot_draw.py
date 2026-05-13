# plot_draw.py
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False


def plot_signal_comparison(
    bits_tx, encoded, bits_rx_hard, llr, bits_dec, label="16-QAM"
):
    """信号流对比图 (已有, 不变)"""
    fig, axes = plt.subplots(5, 1, figsize=(12, 10), sharex=False)
    plt.subplots_adjust(hspace=0.6)

    n1 = min(200, len(bits_tx))
    axes[0].step(range(n1), bits_tx[:n1], where="post", color="b", linewidth=1)
    axes[0].set_title(f"(a) 发射端: 原始信息比特 (前{n1}位)")
    axes[0].set_ylabel("bit值")
    axes[0].set_ylim([-0.2, 1.2])

    n2 = min(400, len(encoded))
    axes[1].step(
        range(n2), encoded[:n2], where="post", color="deepskyblue", linewidth=1
    )
    axes[1].set_title(f"(b) 卷积编码后比特 (码率1/2, 前{n2}位)")
    axes[1].set_ylabel("bit值")
    axes[1].set_ylim([-0.2, 1.2])

    n3 = min(400, len(bits_rx_hard), len(encoded))
    err_idx = np.where(bits_rx_hard[:n3] != encoded[:n3])[0]
    axes[2].step(range(n3), bits_rx_hard[:n3], where="post", color="orange", alpha=0.5)
    axes[2].plot(err_idx, bits_rx_hard[err_idx], "rx", markersize=6)
    total_err = int(np.sum(bits_rx_hard[: len(encoded)] != encoded))
    axes[2].set_title(f"(c) 接收端: {label} 解调后比特 (硬判决, 错误数: {total_err})")
    axes[2].set_ylabel("bit值")
    axes[2].set_ylim([-0.2, 1.2])

    n4 = min(400, len(llr), len(encoded))
    colors = [
        "g"
        if (llr[i] > 0 and encoded[i] == 0) or (llr[i] < 0 and encoded[i] == 1)
        else "r"
        for i in range(n4)
    ]
    axes[3].bar(range(n4), llr[:n4], color=colors, alpha=0.7)
    axes[3].axhline(0, color="black", linestyle="--", linewidth=0.8)
    axes[3].set_title(f"(d) {label} 软解调LLR输出 (绿=正确, 红=错误)")
    axes[3].set_ylabel("LLR")

    n5 = min(200, len(bits_dec), len(bits_tx))
    dec_final = bits_dec[: len(bits_tx)]
    err_dec_idx = np.where(dec_final[:n5] != bits_tx[:n5])[0]
    axes[4].step(range(n5), dec_final[:n5], where="post", color="mediumseagreen")
    axes[4].plot(err_dec_idx, dec_final[err_dec_idx], "rx", markersize=6)
    ber = np.mean(dec_final != bits_tx)
    axes[4].set_title(f"(e) 软判决Viterbi译码输出 (BER={ber:.2e})")
    axes[4].set_ylabel("bit值")
    axes[4].set_xlabel("比特索引")
    axes[4].set_ylim([-0.2, 1.2])

    safe_label = label.replace(" ", "_").replace("-", "_")
    plt.savefig(f"fig/fig1_{safe_label}.svg", dpi=1200, bbox_inches="tight")


# ==============================================================
#  ★ 新增: 星座图 + 信号点分布
# ==============================================================
def plot_constellation(
    tx_symbols,
    rx_before,
    rx_after,
    constellation,
    label="16-QAM",
    bit_table=None,
    show_labels=True,
):
    """
    绘制星座图与信号点分布 (三合一)

    参数:
        tx_symbols    : 发射符号 (2D 复数序列)
        rx_before     : DD 环同步前的接收符号
        rx_after      : DD 环同步后的接收符号
        constellation : 理想星座点 (2D 复数数组)
        label         : 调制方式标签, 如 '16-QAM' 或 '4D-16QAM-SP'
        bit_table     : 可选, (M, k) 比特映射表, 用于在星座点旁标注比特
        show_labels   : 是否标注比特标签 (星座点多时建议关闭)
    """
    M = len(constellation)
    # 星座点多于 16 个时自动关闭标签, 避免重叠
    if M > 16:
        show_labels = False

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    plt.subplots_adjust(wspace=0.3)

    # ---------- 计算统一坐标范围 ----------
    all_points = np.concatenate([tx_symbols, rx_before, rx_after])
    margin = 0.3
    lim = max(np.max(np.abs(all_points.real)), np.max(np.abs(all_points.imag))) + margin

    configs = [
        (tx_symbols, "发射信号 + 理想星座", "tab:blue"),
        (rx_before, "同步前接收信号", "tab:orange"),
        (rx_after, "DD环同步后", "tab:green"),
    ]

    for ax, (data, title, color) in zip(axes, configs):
        # 信号散点
        ax.scatter(
            data.real, data.imag, s=4, alpha=0.25, c=color, label="信号点", zorder=2
        )

        # 理想星座点
        ax.scatter(
            constellation.real,
            constellation.imag,
            s=80,
            c="red",
            marker="x",
            linewidths=2,
            label="理想星座点",
            zorder=5,
        )

        # 比特标签
        if show_labels and bit_table is not None:
            for idx in range(M):
                bits_str = "".join(str(b) for b in bit_table[idx])
                ax.annotate(
                    bits_str,
                    (constellation[idx].real, constellation[idx].imag),
                    textcoords="offset points",
                    xytext=(6, 6),
                    fontsize=7,
                    color="darkred",
                    bbox=dict(boxstyle="round,pad=0.15", fc="lightyellow", alpha=0.8),
                )

        ax.set_title(f"{title}\n({label})", fontsize=12)
        ax.set_xlabel("I (同相)", fontsize=10)
        ax.set_ylabel("Q (正交)", fontsize=10)
        ax.set_xlim([-lim, lim])
        ax.set_ylim([-lim, lim])
        ax.set_aspect("equal")
        ax.grid(True, alpha=0.3)
        ax.axhline(0, color="gray", lw=0.5)
        ax.axvline(0, color="gray", lw=0.5)
        ax.legend(
        loc="upper right", 
        fontsize=8,           # 稍微减小字体
        markerscale=1,      # 【关键】将图例中的标记缩小为原来的 0.5 倍
        borderpad=0.4,        # 减小图例边框与内容的内边距
        labelspacing=0.2,     # 减小图例项之间的垂直间距 (如果有多个图例的话)
        handletextpad=0.3     # 减小标记与文字之间的水平间距
    )

    safe_label = label.replace(" ", "_").replace("-", "_")
    plt.savefig(f"fig/constellation_{safe_label}.svg", dpi=1200, bbox_inches="tight")


def plot_constellation_detail(rx_after, constellation, label="16-QAM", bit_table=None):
    """
    单张详细星座图: 同步后信号 + 判决区域 + 统计信息

    参数:
        rx_after      : DD 环同步后的接收符号
        constellation : 理想星座点
        label         : 调制方式标签
        bit_table     : 可选, 比特映射表
    """
    M = len(constellation)
    show_labels = M <= 16

    fig, ax = plt.subplots(1, 1, figsize=(8, 8))

    # ---------- 信号点 (按最近星座点着色) ----------
    rx = np.asarray(rx_after).ravel()
    dist_sq = np.abs(rx[:, None] - constellation[None, :]) ** 2
    nearest = np.argmin(dist_sq, axis=1)

    # 为每个星座点分配颜色
    cmap = plt.cm.get_cmap("tab20", M)
    for m in range(M):
        mask = nearest == m
        if np.any(mask):
            ax.scatter(
                rx[mask].real, rx[mask].imag, s=6, alpha=0.35, c=[cmap(m)], zorder=2
            )

    # ---------- 理想星座点 ----------
    ax.scatter(
        constellation.real,
        constellation.imag,
        s=120,
        c="red",
        marker="x",
        linewidths=2.5,
        label="理想星座点",
        zorder=5,
    )

    # ---------- 比特标签 ----------
    if show_labels and bit_table is not None:
        for idx in range(M):
            bits_str = "".join(str(b) for b in bit_table[idx])
            ax.annotate(
                bits_str,
                (constellation[idx].real, constellation[idx].imag),
                textcoords="offset points",
                xytext=(8, 8),
                fontsize=8,
                color="darkred",
                fontweight="bold",
                bbox=dict(
                    boxstyle="round,pad=0.2", fc="lightyellow", ec="orange", alpha=0.9
                ),
            )

    # ---------- 判决边界 (Voronoi 近似, 用虚线网格) ----------
    _draw_decision_boundaries(ax, constellation)

    # ---------- 统计信息 ----------
    evm_vals = np.min(np.sqrt(dist_sq), axis=1)
    evm_rms = np.sqrt(np.mean(evm_vals**2))
    avg_power = np.mean(np.abs(rx) ** 2)

    stats_text = (
        f"符号数: {len(rx)}\n"
        f"星座点: {M}\n"
        f"EVM(RMS): {evm_rms:.4f}\n"
        f"EVM(%): {evm_rms / np.sqrt(avg_power) * 100:.1f}%"
    )
    ax.text(
        0.02,
        0.98,
        stats_text,
        transform=ax.transAxes,
        fontsize=9,
        verticalalignment="top",
        bbox=dict(boxstyle="round", fc="white", alpha=0.8),
    )

    # ---------- 格式 ----------
    margin = 0.4
    lim = max(np.max(np.abs(rx.real)), np.max(np.abs(rx.imag))) + margin
    ax.set_xlim([-lim, lim])
    ax.set_ylim([-lim, lim])
    ax.set_aspect("equal")
    ax.set_xlabel("I (同相)", fontsize=11)
    ax.set_ylabel("Q (正交)", fontsize=11)
    ax.set_title(f"{label} 同步后星座图", fontsize=13)
    ax.grid(True, alpha=0.2)
    ax.axhline(0, color="gray", lw=0.5)
    ax.axvline(0, color="gray", lw=0.5)
    ax.legend(
        loc="upper right", 
        fontsize=8,           # 稍微减小字体
        markerscale=0.5,      # 【关键】将图例中的标记缩小为原来的 0.5 倍
        borderpad=0.4,        # 减小图例边框与内容的内边距
        labelspacing=0.2,     # 减小图例项之间的垂直间距 (如果有多个图例的话)
        handletextpad=0.3     # 减小标记与文字之间的水平间距
    )

    safe_label = label.replace(" ", "_").replace("-", "_")
    plt.savefig(
        f"fig/constellation_detail_{safe_label}.svg", dpi=1200, bbox_inches="tight"
    )


def _draw_decision_boundaries(ax, constellation):
    """
    绘制近似判决边界 (相邻星座点中垂线)
    """
    M = len(constellation)
    # 最小距离
    d_min = np.inf
    for i in range(M):
        for j in range(i + 1, M):
            d = abs(constellation[i] - constellation[j])
            if d < d_min:
                d_min = d

    # 对所有距离接近 d_min 的点对, 画中垂线
    for i in range(M):
        for j in range(i + 1, M):
            d = abs(constellation[i] - constellation[j])
            if d < d_min * 1.5:  # 只画较近的点对
                p1 = constellation[i]
                p2 = constellation[j]
                mid = (p1 + p2) / 2

                # 中垂线方向 (旋转 90°)
                direction = p2 - p1
                perp = 1j * direction / abs(direction)

                # 画短线段
                line_len = d_min * 0.6
                start = mid - perp * line_len
                end = mid + perp * line_len
                ax.plot(
                    [start.real, end.real],
                    [start.imag, end.imag],
                    "k-",
                    lw=0.3,
                    alpha=0.4,
                )


def plot_loop_convergence(
    phase_log, freq_log, phase_offset, freq_offset, pilot_len, label="16-QAM"
):
    """
    DD 环路收敛过程图 (可选)
    """
    fig, axes = plt.subplots(3, 1, figsize=(12, 8))
    plt.subplots_adjust(hspace=0.5)

    n_sym = np.arange(len(phase_log))
    true_phase = phase_offset + 2 * np.pi * freq_offset * n_sym

    # (a) 相位跟踪
    axes[0].plot(n_sym, true_phase, "r-", lw=1, alpha=0.7, label="真实相位")
    axes[0].plot(n_sym, phase_log, "b-", lw=1, label="环路估计")
    axes[0].axvline(
        pilot_len, color="green", ls="--", lw=2, label=f"导频结束 (n={pilot_len})"
    )
    axes[0].set_title("(a) 相位跟踪")
    axes[0].set_ylabel("相位 (rad)")
    axes[0].legend()

    # (b) 残余相位误差
    phase_error = true_phase - phase_log
    phase_error = np.mod(phase_error + np.pi, 2 * np.pi) - np.pi
    axes[1].plot(n_sym, np.rad2deg(phase_error), "b-", lw=0.5)
    axes[1].axvline(pilot_len, color="green", ls="--", lw=2)
    axes[1].axhline(0, color="k", lw=0.5)
    axes[1].set_title("(b) 残余相位误差")
    axes[1].set_ylabel("误差 (度)")

    # (c) 频率估计
    true_freq = 2 * np.pi * freq_offset
    axes[2].plot(n_sym, freq_log, "b-", lw=1, label="频率估计")
    axes[2].axhline(
        true_freq, color="r", ls="--", lw=1.5, label=f"真实频偏={true_freq:.5f}"
    )
    axes[2].axvline(pilot_len, color="green", ls="--", lw=2, label="导频结束")
    axes[2].set_title("(c) 频率收敛")
    axes[2].set_ylabel("频率 (rad/symbol)")
    axes[2].set_xlabel("符号索引")
    axes[2].legend()

    safe_label = label.replace(" ", "_").replace("-", "_")
    plt.savefig(f"fig/loop_convergence_{safe_label}.svg", dpi=1200, bbox_inches="tight")
