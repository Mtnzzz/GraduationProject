# main.py — 支持 2D 和 4D 两种模式
import numpy as np
from joblib import Parallel, delayed

from core.dd_loop import dd_loop_carrier_sync
from core.qam import get_min_distance
from core.qam_4d import get_4d_info
from function.config import build_config
from function.simulation import single_trial, run_plot_case
from function.plot_draw import (
    plot_signal_comparison,
    plot_constellation,
    plot_constellation_detail,
    plot_loop_convergence,
)
import matplotlib.pyplot as plt

from parser import parse_args


# ==============================================================
#  主程序
# ==============================================================
def main():
    args = parse_args()
    cfg = build_config(args)

    # ---------- 打印配置 ----------
    print(f"\n{'=' * 55}")
    print(f"  {cfg['M_label']} 仿真配置")
    print(f"{'=' * 55}")
    print(f"  维度           : {cfg['dim']}D")
    print(f"  基础 2D 阶数   : {cfg['M_2d']}")

    if cfg["dim"] == 4:
        d_min_4d, _ = get_4d_info(cfg["constellation_2d"], cfg["pairs"])
        print(f"  4D 模式        : {cfg['mode_4d']}")
        print(f"  4D 符号数      : {len(cfg['pairs'])}")
        print(f"  每 4D 符号比特 : {cfg['k_4d']}")
        print(f"  d_min_4D       : {d_min_4d:.4f}")
    else:
        print(f"  每符号比特数   : {cfg['bits_per_symbol']}")
        print(f"  d_min_2D       : {get_min_distance(cfg['constellation_2d']):.4f}")

    print(f"  BnTs={cfg['BnTs']}, K1={cfg['K1']:.6f}, K2={cfg['K2']:.8f}")
    print(f"  导频={cfg['pilot_len']}, alpha={cfg['alpha']}")
    print(f"  SNR: {cfg['snr_range'][0]:.0f}~{cfg['snr_range'][-1]:.0f} dB")
    print(f"{'=' * 55}\n")

    # 预热
    print("预热 Numba JIT ...")
    _ = dd_loop_carrier_sync(
        np.zeros(10, dtype=complex),
        cfg["constellation_2d"],
        cfg["K1"],
        cfg["K2"],
        alpha=cfg["alpha"],
    )
    print("完成\n")

    if cfg["do_plot"]:
        print(f"========== 单次绘图 (SNR={cfg['snr_plot']} dB) ==========")

        result = run_plot_case(cfg, seed=42)

        bt_display = (
            cfg["bit_table"] if cfg["dim"] == 2 else cfg.get("bit_table_2d", None)
        )

        plot_signal_comparison(
            result["bits_tx"],
            result["encoded"],
            result["bits_rx_hard"],
            result["llr_trunc"],
            result["bits_dec"],
            label=cfg["M_label"],
        )

        plot_constellation(
            tx_symbols=result["mod_sym"],
            rx_before=result["rx_sym"],
            rx_after=result["corrected"],
            constellation=cfg["constellation_2d"],
            label=cfg["M_label"],
            bit_table=bt_display,
        )

        plot_constellation_detail(
            rx_after=result["corrected"],
            constellation=cfg["constellation_2d"],
            label=cfg["M_label"],
            bit_table=bt_display,
        )

        plot_loop_convergence(
            result["phase_log"],
            result["freq_log"],
            cfg["phase_offset"],
            cfg["freq_offset"],
            cfg["pilot_len"],
            label=cfg["M_label"],
        )

        print("========== 绘图完成 ==========\n")

    # ==================== BER 仿真 ====================
    if cfg["do_ber"]:
        print("========== BER vs SNR ==========")
        ber_results = np.zeros(len(cfg["snr_range"]))

        for idx, snr_db in enumerate(cfg["snr_range"]):
            errors_list = Parallel(n_jobs=cfg["n_jobs"], backend="loky")(
                delayed(single_trial)(snr_db, seed, cfg)
                for seed in range(cfg["num_trials"])
            )
            ber_results[idx] = sum(errors_list) / (
                cfg["num_info_bits"] * cfg["num_trials"]
            )
            print(f"  SNR={snr_db:5.1f} dB | BER={ber_results[idx]:.2e}")

        print("========== 仿真结束 ==========")
        plt.figure(figsize=(10, 7))

        # 1. 绘制仿真曲线 (使用半对数坐标)
        plt.semilogy(cfg["snr_range"], ber_results, 'bo-', linewidth=2, markersize=8, label='仿真结果 (4D-128QAM)')

        # 2. (可选) 绘制理论 16QAM 参考线进行对比
        from scipy import special
        snr_linear = 10**(cfg["snr_range"] / 10)
        ber_theory = 0.75 * special.erfc(np.sqrt(0.4 * snr_linear)) 
        plt.semilogy(cfg["snr_range"], ber_theory, 'r-', label='理论曲线')

        # 3. 图表美化设置
        plt.grid(True, which='both', linestyle='--', alpha=0.5) # 开启主次网格
        plt.xlabel('SNR (dB)', fontsize=12)
        plt.ylabel('Bit Error Rate (BER)', fontsize=12)
        plt.title('理论BER曲线', fontsize=14)
        plt.legend()
        plt.ylim(1e-6, 1) # 设置 Y 轴显示范围，防止 0 误码导致图像消失

        # 4. 保存并显示
        plt.savefig("fig/ber_snr_curve.svg", dpi=1200)


if __name__ == "__main__":
    main()
