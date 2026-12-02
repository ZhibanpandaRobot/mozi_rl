"""Command line and calibrated defaults for standup training and evaluation."""

import argparse
from pathlib import Path

from .assets import MODEL_DIR

CMD_TYPES = (("zero", 0.2), ("fwd", 0.3), ("back", 0.1), ("lat", 0.15), ("yaw", 0.15), ("fwd_yaw", 0.1))
DEFAULT_STARTS = (
    "stand:.30,chain:.06,supine0:.04,prone0:.04,q4:.02,near4:.02,prone:.02,supine:.02,side:.03,sit:.03,"
    "fall:.03,tuck:.02,real:.05,wfall:.10,limp:.08,e1435:.12"
)
POOL_SRC = {"wfall": 0, "limp": 1, "e1435": 2}
GETUP_CATS = ("chain", "supine0", "prone0", "q4", "near4", "prone", "supine", "side", "sit", "fall", "tuck", "real")
EVAL_AT_S = 15.0  # 起身起点：回合开始后这么久之内交接到行走模式算成功


def parse():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", choices=["standup"], default="standup")
    p.add_argument("--run-dir", type=Path, default=None)
    p.add_argument("--walk-onnx", default=str(MODEL_DIR / "walk.onnx"), help="行走老师")
    p.add_argument("--getup-teacher", default=str(MODEL_DIR / "getup_teacher.pt"), help="起身老师")
    p.add_argument(
        "--stand-teacher",
        default=str(MODEL_DIR / "stand_teacher.pt"),
        help="起身模式里进入站立阶段（latch）后的老师",
    )
    p.add_argument("--pools", default=str(MODEL_DIR / "standup_pools.npz"), help="推倒/卸力/真机起点姿态池")
    p.add_argument("--starts", default=DEFAULT_STARTS)
    p.add_argument("--num-envs", type=int)
    p.add_argument("--iters", type=int, default=1500)
    p.add_argument("--steps", type=int, default=24)
    p.add_argument("--episode-s", type=float, default=30.0)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--lr-end", type=float, default=2e-5)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--mini-batches", type=int, default=4)
    p.add_argument("--replay", type=int, default=4, help="DAgger 数据聚合使用的最近轮数")
    p.add_argument("--init", default=str(MODEL_DIR / "standup_init.pt"), help="学生初始化 checkpoint")
    p.add_argument("--explore", type=float, default=0.03)
    p.add_argument("--smooth", type=float, default=0.005)
    p.add_argument("--lip", default=".2,.1")
    p.add_argument(
        "--mode-share", type=float, default=0.4, help="每种模式在损失里至少占这么多权重（不足就加权，最多 ×3）"
    )
    p.add_argument("--handoff-hold", type=float, default=0.2)
    p.add_argument("--push-every", default="2,6")
    p.add_argument("--push-big", type=float, default=0.45)
    p.add_argument("--no-push", action="store_true", help="评估行走回归：关掉行走推扰和起身环境自带小推扰")
    p.add_argument("--arm-kp", type=float, default=10.2)
    p.add_argument("--arm-kp-dr", default="0.75,1.3")
    p.add_argument("--pool-noise-deg", type=float, default=3.0)
    p.add_argument("--save-interval", type=int, default=250)
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--eval", default=None, help="评估：检查点路径，或 teacher（组合老师）")
    p.add_argument("--eval-seconds", type=float)
    p.add_argument("--eval-case", choices=["mixed", "walk"], default="mixed")
    p.add_argument("--eval-out", default=None)
    p.add_argument("--export", default=None, help="只导出该检查点为 ONNX")
    args = p.parse_args()
    if args.eval_case == "walk":
        if not args.eval:
            p.error("--eval-case walk requires --eval")
        args.no_push = True
        args.starts = "stand:1"
    if args.num_envs is None:
        args.num_envs = (1024 if args.eval_case == "walk" else 2048) if args.eval else 4096
    if args.eval_seconds is None:
        args.eval_seconds = 30.0 if args.eval_case == "walk" else 40.0
    if not (args.eval or args.export or args.run_dir):
        p.error("training requires --run-dir")
    if min(args.num_envs, args.iters, args.steps, args.replay, args.epochs, args.mini_batches, args.save_interval) < 1:
        p.error("training counts must be positive")
    return args
