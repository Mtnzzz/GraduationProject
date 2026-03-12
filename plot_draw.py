import matplotlib.pyplot as plt
import numpy as np

# 解决中文显示问题
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]  # 指定默认字体为黑体
plt.rcParams["axes.unicode_minus"] = False  # 解决保存图像是负号'-'显示为方块的问题


def plot_signal_comparison(bits_tx, encoded, bits_rx_hard, llr, bits_dec):
    """
    仿照 MATLAB 风格绘制信号流对比图
    """
    fig, axes = plt.subplots(5, 1, figsize=(12, 10), sharex=False)
    plt.subplots_adjust(hspace=0.6)

    # (a) 发射端：原始信息比特
    axes[0].step(
        range(len(bits_tx[:200])), bits_tx[:200], where="post", color="b", linewidth=1
    )
    axes[0].set_title("(a) 发射端: 原始信息比特 (展示前200位)")
    axes[0].set_ylabel("bit值")
    axes[0].set_ylim([-0.2, 1.2])

    # (b) 卷积编码后比特
    axes[1].step(
        range(len(encoded[:400])),
        encoded[:400],
        where="post",
        color="deepskyblue",
        linewidth=1,
    )
    axes[1].set_title("(b) 卷积编码后比特 (码率1/2, 展示前400位)")
    axes[1].set_ylabel("bit值")
    axes[1].set_ylim([-0.2, 1.2])

    # (c) 接收端：解调后硬判决 (标记错误)
    # 假设 bits_rx_hard 是对 corrected 信号直接硬判决的结果
    err_idx = np.where(bits_rx_hard[:400] != encoded[:400])[0]
    axes[2].step(
        range(len(bits_rx_hard[:400])),
        bits_rx_hard[:400],
        where="post",
        color="orange",
        alpha=0.5,
    )
    axes[2].plot(err_idx, bits_rx_hard[err_idx], "rx", markersize=6, label="错误位")
    axes[2].set_title(
        f"(c) 接收端: 解调后比特 (硬判决对比，错误数: {len(np.where(bits_rx_hard != encoded)[0])})"
    )
    axes[2].set_ylabel("bit值")
    axes[2].set_ylim([-0.2, 1.2])

    # (d) 软解调 LLR 输出
    # 绿色代表符号正确（LLR极性与编码比特一致），红色代表错误
    colors = [
        "g"
        if (llr[i] > 0 and encoded[i] == 0) or (llr[i] < 0 and encoded[i] == 1)
        else "r"
        for i in range(400)
    ]
    axes[3].bar(range(400), llr[:400], color=colors, alpha=0.7)
    axes[3].axhline(0, color="black", linestyle="--", linewidth=0.8)
    axes[3].set_title("(d) 软解调LLR输出 (绿=置信正确, 红=置信错误)")
    axes[3].set_ylabel("LLR")

    # (e) 软判决 Viterbi 译码输出
    dec_final = bits_dec[: len(bits_tx)]
    err_dec_idx = np.where(dec_final[:200] != bits_tx[:200])[0]
    axes[4].step(
        range(len(dec_final[:200])),
        dec_final[:200],
        where="post",
        color="mediumseagreen",
    )
    axes[4].plot(err_dec_idx, dec_final[err_dec_idx], "rx", markersize=6)
    ber = np.mean(dec_final != bits_tx)
    axes[4].set_title(f"(e) 软判决Viterbi译码输出 (BER={ber:.2e})")
    axes[4].set_ylabel("bit值")
    axes[4].set_xlabel("比特索引")
    axes[4].set_ylim([-0.2, 1.2])
    plt.savefig('fig/fig1.png', dpi=150, bbox_inches='tight')
