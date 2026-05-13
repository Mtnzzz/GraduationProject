import numpy as np
from commpy.channelcoding import Trellis
from core.qam import (
    generate_qam,
    get_recommended_params,
)
from core.qam_4d import (
    generate_qam_4d,
    get_recommended_params_4d,
)


def build_config(args):
    """构建统一配置, 根据 dim 选择 2D 或 4D"""
    M_2d = args.order
    dim = args.dim

    if dim == 2:
        # ========== 2D 模式 (与之前一致) ==========
        constellation, bit_table, bps = generate_qam(M_2d)
        rec = get_recommended_params(M_2d)

        cfg = dict(
            dim=2,
            M_2d=M_2d,
            M_label=f"{M_2d}-QAM",
            constellation_2d=constellation,
            bit_table=bit_table,
            bits_per_symbol=bps,  # 每调制单元的比特数
            pairs=None,
            mode_4d=None,
        )

    else:
        # ========== 4D 模式 ==========
        mode_4d = args.mode_4d
        (constellation_2d, bit_table_2d, pairs, bit_table_4d, k_2d, k_4d) = (
            generate_qam_4d(M_2d, mode=mode_4d)
        )
        rec = get_recommended_params_4d(M_2d, mode=mode_4d)

        cfg = dict(
            dim=4,
            M_2d=M_2d,
            M_label=f"4D-{M_2d}QAM-{mode_4d.upper()}",
            constellation_2d=constellation_2d,
            bit_table_2d=bit_table_2d,
            bit_table=bit_table_4d,  # 用于 Viterbi 后比较
            bits_per_symbol=k_4d,  # 每 4D 单元的比特数
            pairs=pairs,
            k_2d=k_2d,
            k_4d=k_4d,
            mode_4d=mode_4d,
        )

    # 通用参数
    BnTs = args.bnts or rec["BnTs"]
    zeta = 0.707
    Kp = 1.0
    theta = BnTs / (zeta + 1 / (4 * zeta))
    K1 = 4 * zeta * theta / (1 + 2 * zeta * theta + theta**2) / Kp
    K2 = 4 * theta**2 / (1 + 2 * zeta * theta + theta**2) / Kp

    cfg.update(
        dict(
            num_info_bits=args.bits,
            num_trials=args.trials,
            n_jobs=args.jobs,
            phase_offset=np.deg2rad(args.phase_offset),
            freq_offset=args.freq_offset,
            BnTs=BnTs,
            K1=K1,
            K2=K2,
            pilot_len=args.pilot_len or rec["pilot_len"],
            alpha=args.alpha or rec["alpha"],
            snr_range=np.arange(
                args.snr_min or rec["snr_range"][0],
                (args.snr_max or rec["snr_range"][1]) + 0.1,
                args.snr_step or rec["snr_range"][2],
            ),
            snr_plot=args.snr_plot or rec["snr_plot"],
            trellis=Trellis(memory=np.array([6]), g_matrix=np.array([[0o171, 0o133]])),
            tb_depth=35,
            do_plot=not args.no_plot,
            do_ber=not args.no_ber,
        )
    )
    # 第 1 段更新：通用参数
    cfg.update(
        dict(
            num_info_bits=args.bits,
            num_trials=args.trials,
            n_jobs=args.jobs,
            phase_offset=np.deg2rad(args.phase_offset),
            freq_offset=args.freq_offset,
            BnTs=BnTs,
            K1=K1,
            K2=K2,
            pilot_len=args.pilot_len or rec["pilot_len"],
            alpha=args.alpha or rec["alpha"],
            snr_range=np.arange(
                args.snr_min or rec["snr_range"][0],
                (args.snr_max or rec["snr_range"][1]) + 0.1,
                args.snr_step or rec["snr_range"][2],
            ),
            snr_plot=args.snr_plot or rec["snr_plot"],
            trellis=Trellis(memory=np.array([6]), g_matrix=np.array([[0o171, 0o133]])),
            tb_depth=35,
            do_plot=not args.no_plot,
            do_ber=not args.no_ber,
        )
    )

    cfg.update(
        dict(
            fs=1e6,
            fc=2.4e9,
            K_rice=5,
            eta_GR=0.3,
            N_sc=6,
            pos_uav_init=np.array([0.0, 0.0, 50.0]),
            v_uav=np.array([20.0, 0.0, 0.0]),
            pos_car=np.array([100.0, 20.0, 0.0]),
            v_car=np.array([15.0, 0.0, 0.0]),
            r_ant=np.array([0.0, 0.5, -0.2]),
            omega=np.array([0.2, 0.1, 0.05]),
        )
    )

    return cfg

    return cfg
