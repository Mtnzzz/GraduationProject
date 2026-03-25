import argparse


def parse_args():
    parser = argparse.ArgumentParser(
        description="通用 M-QAM 仿真 (支持 2D/4D)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--order", "-M", type=int, default=16, help="基础 2D QAM 阶数")
    # ★ 新增维度参数
    parser.add_argument(
        "--dim", "-d", type=int, default=2, choices=[2, 4], help="调制维度 (2 或 4)"
    )
    parser.add_argument(
        "--mode-4d",
        type=str,
        default="sp",
        choices=["cartesian", "sp"],
        help="4D 模式: cartesian(笛卡尔积) / sp(集合划分)",
    )
    parser.add_argument("--bits", "-n", type=int, default=2000)
    parser.add_argument("--trials", "-t", type=int, default=20)
    parser.add_argument("--jobs", "-j", type=int, default=-1)
    parser.add_argument("--phase-offset", type=float, default=35.0)
    parser.add_argument("--freq-offset", type=float, default=0.001)
    parser.add_argument("--bnts", type=float, default=None)
    parser.add_argument("--pilot-len", type=int, default=None)
    parser.add_argument("--alpha", type=float, default=None)
    parser.add_argument("--snr-min", type=float, default=None)
    parser.add_argument("--snr-max", type=float, default=None)
    parser.add_argument("--snr-step", type=float, default=None)
    parser.add_argument("--snr-plot", type=float, default=None)
    parser.add_argument("--no-plot", action="store_true")
    parser.add_argument("--no-ber", action="store_true")
    return parser.parse_args()
