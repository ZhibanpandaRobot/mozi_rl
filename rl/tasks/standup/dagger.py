"""Online DAgger for the combined walk and get-up standup student."""

import json
import math
import shutil
import sys
import time
from pathlib import Path

from ..walk import robot
from .assets import MODEL_DIR
from .recipe import CMD_TYPES, EVAL_AT_S, GETUP_CATS, POOL_SRC, parse

# ---------------------------------------------------------------- main


def main():
    a = parse()
    import numpy as np
    import torch

    from .student import export_onnx, load_student, load_teacher, save_student

    if a.export:
        st = load_student(a.export)
        out = Path(a.export).with_name("standup.onnx")
        if out.exists():
            raise FileExistsError(f"Export already exists: {out}")
        print(f"[export] {out}  onnx vs torch {export_onnx(st, out):.2e}")
        return
    evaluating = a.eval is not None
    need_teachers = not evaluating or a.eval == "teacher"
    inputs = [a.pools]
    if need_teachers:
        inputs.extend([a.walk_onnx, a.getup_teacher, a.stand_teacher])
    inputs.extend(MODEL_DIR / file for file in ("getup_ref.npz", "getup_rsi.npz", "real_fallen.npz", "real_dead.npz"))
    checkpoint = a.eval if evaluating else a.init
    if checkpoint and checkpoint != "teacher":
        inputs.append(checkpoint)
    missing = [str(path) for path in inputs if not Path(path).is_file()]
    if missing:
        raise FileNotFoundError("Missing standup inputs: " + ", ".join(missing))
    if not evaluating:
        assert a.run_dir is not None
        if a.run_dir.exists() and any(a.run_dir.iterdir()):
            sys.exit(f"{a.run_dir} 已存在且非空")
        a.run_dir.mkdir(parents=True, exist_ok=True)
        (a.run_dir / "args.json").write_text(json.dumps({k: str(v) for k, v in vars(a).items()}, indent=1))
    torch.manual_seed(a.seed + (1000 if evaluating else 0))
    from ...core.runtime import load_mjlab

    load_mjlab()
    import onnxruntime as ort
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.utils.lab_api.math import quat_from_euler_xyz, quat_mul

    from . import env as su
    from . import getup as gu

    st = gu.GetupSettings(
        robot="real",
        arm_kp=a.arm_kp,
        randomize=True,
        realism=True,
        realism_start=1.0,
        realism_ramp=(0, 1),
        assist=False,
        level_start=1.0,
        stand_push=False,
        tuck_w=0.0,
        real_w=0.0,
        real_noise_deg=4.0,
    )
    st.arm_kp_dr1 = tuple(float(x) for x in a.arm_kp_dr.split(","))
    cfg = gu.environment(st, num_envs=a.num_envs, play=False)
    cfg.episode_length_s = a.episode_s
    if a.no_push:
        cfg.events.pop("push_all", None)
    cfg.seed = a.seed
    env = ManagerBasedRlEnv(cfg, device="cuda:0")
    env.sim.expand_model_fields(("dof_frictionloss", "dof_damping"))
    w = RslRlVecEnvWrapper(env)
    dev = env.device
    n = env.num_envs
    r = su._robot(env)
    s = gu.gstate(env)
    J = list(gu.ACTION_JOINTS)
    dt = env.step_dt

    # ---- 老师
    if need_teachers:
        g_teacher = load_teacher(a.getup_teacher, dev)
        s_teacher = load_teacher(a.stand_teacher, dev)
        import onnx

        reference = onnx.load(a.walk_onnx)
        for io in (*reference.graph.input, *reference.graph.output):
            io.type.tensor_type.shape.dim[0].dim_param = "N"
        sess = ort.InferenceSession(reference.SerializeToString(), providers=["CPUExecutionProvider"])

    if tuple(J) != robot.ACTION_NAMES:
        raise ValueError("Get-up joint order differs from walk")
    walk_lo, walk_hi = torch.tensor(
        (robot.BOUNDS.T - robot.HOME[1:]) / robot.ACTION_SCALE, dtype=torch.float32, device=dev
    )
    glo, ghi = (x.to(dev).reshape(-1) for x in gu.soft_bounds(s.info, dev, 0.0))
    ulo, uhi = torch.minimum(walk_lo, glo), torch.maximum(walk_hi, ghi)

    def walk_label(o60, cmd):
        o = o60.clone()
        o[:, 42:60] = torch.maximum(torch.minimum(o[:, 42:60], walk_hi), walk_lo)
        x = torch.cat([o, cmd], -1).float().cpu().numpy()
        raw = torch.from_numpy(sess.run(None, {"obs": x})[0]).to(dev)
        return torch.maximum(torch.minimum(raw, walk_hi), walk_lo)

    # ---- 学生
    student = load_student(a.eval if evaluating else a.init).to(dev) if a.eval != "teacher" else None

    # ---- 起点
    starts = [(k, float(v)) for k, v in (x.split(":") for x in a.starts.split(","))]
    names = [k for k, _ in starts]
    for k in names:
        assert k == "stand" or k in GETUP_CATS or k in POOL_SRC, k
    sw = torch.tensor([v for _, v in starts], device=dev)
    zp = np.load(a.pools)
    assert [str(x) for x in zp["names"]] == J
    pools = {
        k: tuple(torch.tensor(zp[f][zp["src"] == si], device=dev, dtype=torch.float32) for f in ("q", "grav", "z"))
        for k, si in POOL_SRC.items()
    }
    lim = s.info["hard_limits"]
    hlo = torch.tensor([lim[k][0] for k in J], device=dev)
    hhi = torch.tensor([lim[k][1] for k in J], device=dev)
    E = dict(
        start=torch.zeros(n, dtype=torch.long, device=dev),
        mode=torch.ones(n, dtype=torch.long, device=dev),
        cmd=torch.zeros(n, 3, device=dev),
        cmd_t=torch.zeros(n, device=dev),
        cmd_set=torch.zeros(n, device=dev),
        cmd_kind=torch.zeros(n, dtype=torch.long, device=dev),
        push_t=torch.zeros(n, device=dev),
        last_push=torch.full((n,), -99.0, device=dev),
        mode_t=torch.zeros(n, device=dev),
        first_walk=torch.full((n,), -1.0, device=dev),
        ep_t=torch.zeros(n, device=dev),
        judged=torch.zeros(n, dtype=torch.bool, device=dev),
        up_cnt=torch.zeros(n, dtype=torch.long, device=dev),
        max_h=torch.zeros(n, device=dev),
        ever_latch=torch.zeros(n, dtype=torch.bool, device=dev),
        ever_up=torch.zeros(n, dtype=torch.bool, device=dev),
        latch_t=torch.full((n,), -1.0, device=dev),
    )
    pe = tuple(float(x) for x in a.push_every.split(",")) if not a.no_push else (1e6, 1e6)

    def sample_cmd(m):
        p = torch.tensor([x[1] for x in CMD_TYPES], device=dev)
        k = torch.multinomial(p, m, replacement=True)
        u = lambda lo_, hi_: lo_ + (hi_ - lo_) * torch.rand(m, device=dev)
        sg = torch.where(torch.rand(m, device=dev) < 0.5, -1.0, 1.0)
        c = torch.zeros(m, 3, device=dev)
        c[:, 0] = torch.where(
            k == 1, u(0.15, 0.5), torch.where(k == 2, u(-0.3, -0.1), torch.where(k == 5, u(0.15, 0.4), 0.0))
        )
        c[:, 1] = torch.where(k == 3, sg * u(0.08, 0.2), 0.0)
        c[:, 2] = torch.where(k == 4, sg * u(0.3, 0.8), torch.where(k == 5, sg * u(0.2, 0.5), 0.0))
        return c, k

    def write_pose(ids, q18, gb, z):
        m = len(ids)
        q = r.data.default_joint_pos[ids].clone() * 0.0
        q[:, s.ids] = q18
        r.write_joint_state_to_sim(q, torch.zeros_like(q), env_ids=ids)
        tgt = torch.tensor([0.0, 0.0, -1.0], device=dev).expand_as(gb)
        ax = torch.cross(gb, tgt, dim=-1)
        sn = ax.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        ang = torch.atan2(sn, (gb * tgt).sum(-1, keepdim=True))
        qg = torch.cat([torch.cos(ang / 2), ax / sn * torch.sin(ang / 2)], -1)
        zero = torch.zeros(m, device=dev)
        yaw = (torch.rand(m, device=dev) * 2 - 1) * math.pi
        quat = quat_mul(quat_from_euler_xyz(zero, zero, yaw), qg)
        pos = env.scene.env_origins[ids].clone()
        pos[:, 2] += z
        r.write_root_link_pose_to_sim(torch.cat([pos, quat], -1), env_ids=ids)
        r.write_root_link_velocity_to_sim(torch.zeros(m, 6, device=dev), env_ids=ids)

    def reset_episode(env_, env_ids):
        if env_ids is None:
            env_ids = torch.arange(n, device=dev)
        k = torch.multinomial(sw, len(env_ids), replacement=True)
        for ci in k.unique():
            ids = env_ids[k == ci]
            nm = names[int(ci)]
            gu.e_reset_getup(env_, ids, category=nm if nm in GETUP_CATS else "q4")
            if nm == "stand":
                q18 = s.home.expand(len(ids), -1) + torch.randn(len(ids), len(J), device=dev) * math.radians(2.0)
                q = r.data.default_joint_pos[ids].clone()
                q[:, s.ids] = torch.max(torch.min(q18, hhi), hlo)
                r.write_joint_state_to_sim(q, torch.zeros_like(q), env_ids=ids)
                rs = r.data.default_root_state[ids].clone()
                zero = torch.zeros(len(ids), device=dev)
                yaw = (torch.rand(len(ids), device=dev) * 2 - 1) * math.pi
                r.write_root_link_pose_to_sim(
                    torch.cat(
                        [
                            rs[:, :3] + env.scene.env_origins[ids],
                            quat_mul(quat_from_euler_xyz(zero, zero, yaw), rs[:, 3:7]),
                        ],
                        -1,
                    ),
                    env_ids=ids,
                )
                r.write_root_link_velocity_to_sim(torch.zeros(len(ids), 6, device=dev), env_ids=ids)
                s.a0[ids] = 0.0
            elif nm in POOL_SRC:
                pq_, pg, pz = pools[nm]
                j = torch.randint(len(pq_), (len(ids),), device=dev)
                q18 = pq_[j] + torch.randn(len(ids), len(J), device=dev) * math.radians(a.pool_noise_deg)
                q18 = torch.max(torch.min(q18, hhi), hlo)
                gb = pg[j] + torch.randn(len(ids), 3, device=dev) * 0.03
                write_pose(ids, q18, gb / gb.norm(dim=-1, keepdim=True), pz[j] + 0.01)
                s.a0[ids] = 0.0
            s.a0[ids] = torch.max(torch.min(s.a0[ids], uhi), ulo)
        E["start"][env_ids] = k
        E["mode"][env_ids] = torch.where(torch.tensor([nm == "stand" for nm in names], device=dev)[k], 0, 1)
        c, ck = sample_cmd(len(env_ids))
        E["cmd"][env_ids] = c
        E["cmd_kind"][env_ids] = ck
        E["cmd_t"][env_ids] = 3.0 + 3.0 * torch.rand(len(env_ids), device=dev)
        E["cmd_set"][env_ids] = 0.0
        E["push_t"][env_ids] = pe[0] + (pe[1] - pe[0]) * torch.rand(len(env_ids), device=dev)
        E["last_push"][env_ids] = -99.0
        E["mode_t"][env_ids] = 0.0
        E["first_walk"][env_ids] = -1.0
        E["ep_t"][env_ids] = 0.0
        E["judged"][env_ids] = False
        E["up_cnt"][env_ids] = 0
        E["max_h"][env_ids] = 0.0
        E["ever_latch"][env_ids] = False
        E["ever_up"][env_ids] = False
        E["latch_t"][env_ids] = -1.0

    env.event_manager.get_term_cfg("reset_getup").func = reset_episode

    lip_w, lip_s = (float(x) for x in a.lip.split(",")) if a.lip and a.lip != "0" else (0.0, 0.1)
    HOLD = max(1, int(round(a.handoff_hold / dt)))
    tbw = None
    if not evaluating:
        from torch.utils.tensorboard import SummaryWriter

        tbw = SummaryWriter(str(a.run_dir))
        logf = open(a.run_dir / "standup.log", "a")
    else:
        logf = None

    def log(msg):
        print(msg, flush=True)
        if logf:
            logf.write(msg + "\n")
            logf.flush()

    # ---- 统计（每个窗口清零）
    def new_stats():
        return dict(
            walk_steps=0,
            getup_steps=0,
            falls=0,
            falls_pushed=0,
            falls_spont=0,
            handoffs=0,
            ho_time=[],
            trk=torch.zeros(3, device=dev),
            trk_n=0,
            judged=torch.zeros(len(names), device=dev),
            judged_ok=torch.zeros(len(names), device=dev),
            judged_t=torch.zeros(len(names), device=dev),
            pushes=0,
            push_big=0,
            ho_fall3=0,
            fail_cls=torch.zeros(len(names), 5, device=dev),
            latch_t=torch.zeros(len(names), device=dev),
            latch_n=torch.zeros(len(names), device=dev),
        )

    S = new_stats()

    def rollout_step(obs, beta, explore, use_student):
        o60 = obs["actor"]
        tilt = su._tilt(env)
        wxy = r.data.root_link_ang_vel_b[:, :2].norm(dim=-1)
        h = su._height(env) / s.info["stand_height"]
        thr = torch.deg2rad((26.0 - 2.5 * wxy).clamp(15.0, 26.0))
        to_g = (E["mode"] == 0) & ((tilt > thr) | (h < 0.6))
        upright = (tilt < math.radians(15.0)) & (h > 0.85) & (wxy < 1.0)
        E["up_cnt"] = torch.where(upright, E["up_cnt"] + 1, torch.zeros_like(E["up_cnt"]))
        gm = E["mode"] == 1
        E["max_h"] = torch.where(gm, torch.maximum(E["max_h"], h), E["max_h"])
        E["latch_t"] = torch.where(gm & s.latch & ~E["ever_latch"], E["ep_t"], E["latch_t"])
        E["ever_latch"] |= gm & s.latch
        E["ever_up"] |= gm & upright
        to_w = (E["mode"] == 1) & (E["up_cnt"] >= HOLD)
        pushed_recent = (E["ep_t"] - E["last_push"]) < 1.5
        S["falls"] += int(to_g.sum())
        S["falls_pushed"] += int((to_g & pushed_recent).sum())
        S["ho_fall3"] += int((to_g & ~pushed_recent & (E["ep_t"] - E["mode_t"] < 3.0)).sum())
        S["falls_spont"] += int((to_g & ~pushed_recent).sum())
        S["handoffs"] += int(to_w.sum())
        if to_w.any():
            S["ho_time"].append((E["ep_t"] - E["mode_t"])[to_w].cpu())
        E["first_walk"] = torch.where(to_w & (E["first_walk"] < 0), E["ep_t"], E["first_walk"])
        E["mode"] = torch.where(to_g, 1, torch.where(to_w, 0, E["mode"]))
        E["mode_t"] = torch.where(to_g | to_w, E["ep_t"], E["mode_t"])
        walk = E["mode"] == 0
        S["walk_steps"] += int(walk.sum())
        S["getup_steps"] += int((~walk).sum())
        # 跟踪误差：行走模式进入 > 1 s、换指令 > 1 s、推后 > 2 s
        ok = (
            walk
            & (E["ep_t"] - E["mode_t"] > 1.0)
            & (E["ep_t"] - E["cmd_set"] > 1.0)
            & ((E["ep_t"] - E["last_push"]) > 2.0)
        )
        if ok.any():
            v = torch.cat([r.data.root_link_lin_vel_b[:, :2], r.data.root_link_ang_vel_b[:, 2:3]], -1)
            S["trk"] += (v - E["cmd"])[ok].abs().sum(0)
            S["trk_n"] += int(ok.sum())
        cmd_in = torch.where((E["mode"] == 1).unsqueeze(-1), torch.zeros_like(E["cmd"]), E["cmd"])
        o63 = torch.cat([o60, cmd_in], -1)
        lab = None
        if need_teachers:
            lab_w = walk_label(o60, E["cmd"])
            lab_g = torch.where(s.latch.unsqueeze(-1), s_teacher(obs), g_teacher(obs))
            lab = torch.where(walk.unsqueeze(-1), lab_w, lab_g.clamp(ulo, uhi))
        if use_student:
            mu = student(o63)
            ex = mu + torch.randn_like(mu) * explore if explore > 0 else mu
            if beta > 0.0:
                ex = torch.where((torch.rand(n, device=dev) < beta).unsqueeze(-1), lab, ex)
        else:
            ex = lab
        ex = torch.maximum(torch.minimum(ex, uhi), ulo)
        # 行走模式下的推
        due = walk & (E["ep_t"] >= E["push_t"])
        if due.any():
            ids = torch.nonzero(due).squeeze(-1)
            m = len(ids)
            big = torch.rand(m, device=dev) < a.push_big
            vm = torch.where(big, 0.5 + 0.8 * torch.rand(m, device=dev), 0.5 * torch.rand(m, device=dev))
            th = torch.rand(m, device=dev) * 2 * math.pi
            am = 2.0 * torch.rand(m, device=dev) * torch.where(big, 1.0, 0.5)
            ta = torch.rand(m, device=dev) * 2 * math.pi
            v = torch.cat([r.data.root_link_lin_vel_w[ids], r.data.root_link_ang_vel_w[ids]], -1).clone()
            v[:, 0] += vm * torch.cos(th)
            v[:, 1] += vm * torch.sin(th)
            v[:, 3] += am * torch.cos(ta)
            v[:, 4] += am * torch.sin(ta)
            r.write_root_link_velocity_to_sim(v, env_ids=ids)
            E["last_push"][ids] = E["ep_t"][ids]
            S["pushes"] += m
            S["push_big"] += int(big.sum())
        E["push_t"] = torch.where(due, E["ep_t"] + pe[0] + (pe[1] - pe[0]) * torch.rand(n, device=dev), E["push_t"])
        # 换指令
        ch = E["ep_t"] >= E["cmd_t"]
        if ch.any():
            c, ck = sample_cmd(n)
            E["cmd"] = torch.where(ch.unsqueeze(-1), c, E["cmd"])
            E["cmd_kind"] = torch.where(ch, ck, E["cmd_kind"])
            E["cmd_t"] = torch.where(ch, E["ep_t"] + 3.0 + 3.0 * torch.rand(n, device=dev), E["cmd_t"])
            E["cmd_set"] = torch.where(ch, E["ep_t"], E["cmd_set"])
        obs2, _, dones, _ = w.step(ex)
        E["ep_t"] = torch.where(dones.bool(), E["ep_t"], E["ep_t"] + dt)
        # 起身起点判定：EVAL_AT_S 内交接到行走模式
        jd = ~E["judged"] & (E["ep_t"] >= EVAL_AT_S)
        if jd.any():
            idx = E["start"][jd]
            okk = (E["first_walk"][jd] >= 0).float()
            S["judged"].index_add_(0, idx, torch.ones_like(okk))
            S["judged_ok"].index_add_(0, idx, okk)
            S["judged_t"].index_add_(0, idx, torch.where(okk > 0, E["first_walk"][jd], torch.zeros_like(okk)))
            # 失败分阶段（15 s 时还没交接）：0 没撑起(最高<0.5 站高) 1 半起没进站立阶段 2 进了站立阶段没直立过 3 直立过但没稳住 0.5 s
            fail = jd & (E["first_walk"] < 0)
            cls = torch.where(E["max_h"] < 0.5, 0, torch.where(~E["ever_latch"], 1, torch.where(~E["ever_up"], 2, 3)))
            if fail.any():
                S["fail_cls"].index_put_(
                    (E["start"][fail], cls[fail]), torch.ones(int(fail.sum()), device=dev), accumulate=True
                )
            okj = jd & (E["first_walk"] >= 0)  # 4 = 成功
            if okj.any():
                S["fail_cls"].index_put_(
                    (E["start"][okj], torch.full_like(E["start"][okj], 4)),
                    torch.ones(int(okj.sum()), device=dev),
                    accumulate=True,
                )
            lj = jd & (E["latch_t"] >= 0)
            if lj.any():
                S["latch_t"].index_add_(0, E["start"][lj], E["latch_t"][lj])
                S["latch_n"].index_add_(0, E["start"][lj], torch.ones(int(lj.sum()), device=dev))
            E["judged"] |= jd
        return obs2, o63, lab, walk

    def summary(it, extra=""):
        ws = max(1, S["walk_steps"]) * dt / 60.0
        lines = []
        trk = (S["trk"] / max(1, S["trk_n"])).tolist()
        ho = torch.cat(S["ho_time"]) if S["ho_time"] else torch.zeros(0)
        stand_i = names.index("stand") if "stand" in names else -1
        lines.append(
            f"[{it:5d}] {extra}行走占比 {S['walk_steps'] / max(1, S['walk_steps'] + S['getup_steps']):.2f}  "
            f"摔倒/行走分钟 {S['falls'] / ws:.2f}（推后 {S['falls_pushed'] / ws:.2f} 自己 {S['falls_spont'] / ws:.2f}）  "
            f"推 {S['pushes']}（大 {S['push_big']}）  交接 {S['handoffs']}（起身用时 p50 "
            f"{float(ho.median()) if len(ho) else float('nan'):.1f} s）  交接后 3 s 内自己摔倒 {S['ho_fall3'] / max(1, S['handoffs']):.3f}  跟踪 |e| vx {trk[0]:.3f} vy {trk[1]:.3f} wz {trk[2]:.3f}"
        )
        succ = {}
        for i, nm in enumerate(names):
            if i == stand_i or S["judged"][i] < 1:
                continue
            succ[nm] = (
                float(S["judged_ok"][i] / S["judged"][i]),
                int(S["judged"][i]),
                float(S["judged_t"][i] / S["judged_ok"][i].clamp(min=1)),
            )
        if succ:
            lines.append(
                "        起身成功(15 s 内交接): " + "  ".join(f"{k} {v[0]:.2f}/{v[1]}" for k, v in succ.items())
            )
        fc = S["fail_cls"]
        tot = fc.sum(0)
        if tot.sum() > 0:
            pct = (tot / tot.sum()).tolist()
            lines.append(
                f"        合计 {int(tot.sum())} 回合：成功 {pct[4]:.3f}  没撑起 {pct[0]:.3f}  "
                f"半起没进站立阶段 {pct[1]:.3f}  进站立阶段没直立 {pct[2]:.3f}  直立过没稳住 {pct[3]:.3f}"
            )
            lt = (S["latch_t"].sum() / S["latch_n"].sum().clamp(min=1)).item()
            lines.append(
                f"        进入站立阶段平均用时 {lt:.2f} s；按起点（成功/没撑起/半起/站立阶段没直立/没稳住）: "
                + "  ".join(
                    f"{nm} "
                    + "/".join(f"{x:.2f}" for x in (fc[i] / fc[i].sum().clamp(min=1))[[4, 0, 1, 2, 3]].tolist())
                    for i, nm in enumerate(names)
                    if fc[i].sum() > 0
                )
            )
        judged_getup = sum(v[1] for v in succ.values())
        getup_rate = sum(v[0] * v[1] for v in succ.values()) / judged_getup if judged_getup else None
        return lines, dict(
            getup_success_15s=getup_rate,
            judged_getup_starts=judged_getup,
            ho_fall3=S["ho_fall3"] / max(1, S["handoffs"]),
            ho_p50=float(ho.median()) if len(ho) else None,
            fail_cls=S["fail_cls"].tolist(),
            fall_per_walk_min=S["falls"] / ws,
            fall_pushed=S["falls_pushed"] / ws,
            fall_spont=S["falls_spont"] / ws,
            handoffs=S["handoffs"],
            track=trk,
            getup_success=succ,
            walk_frac=S["walk_steps"] / max(1, S["walk_steps"] + S["getup_steps"]),
        )

    obs, _ = w.reset()
    s.level = torch.tensor(1.0, device=dev)

    # ---------------- 评估
    if evaluating:
        T = int(a.eval_seconds / dt)
        with torch.no_grad():
            if student is not None:
                student.eval()
            for _ in range(T):
                obs, *_ = rollout_step(obs, 0.0, 0.0, a.eval != "teacher")
        lines, res = summary(T, extra=f"评估 {a.eval} {a.eval_seconds:.0f} s  ")
        log("\n".join(lines))
        out = Path(
            a.eval_out
            or (
                Path(a.eval).parent / f"{Path(a.eval).stem}_{a.eval_case}.json"
                if a.eval != "teacher"
                else MODEL_DIR / "eval_teacher.json"
            )
        )
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps(
                dict(ckpt=a.eval, case=a.eval_case, seconds=a.eval_seconds, n=n, result=res, text=lines),
                indent=1,
                ensure_ascii=False,
            )
        )
        env.close()
        return

    # ---------------- 训练
    params = list(student.parameters())
    opt = torch.optim.Adam(params, lr=a.lr)
    log(f"[standup] walk {a.walk_onnx}  起身老师 {a.getup_teacher}  envs {n}  iters {a.iters}  起点 {a.starts}")
    log(
        "[standup] 统一边界(°): "
        + ", ".join(
            f"{j} [{math.degrees(float(l)):.0f},{math.degrees(float(h_)):.0f}]"
            for j, l, h_ in zip(J, ulo, uhi, strict=True)
        )
    )
    t0 = time.time()
    stopped = None
    RB = []
    for it in range(a.iters + 1):
        beta = 1.0 if it == 0 else 0.0  # standup teacher warm start, then student rollouts
        O, L, Mw = [], [], []
        with torch.no_grad():
            student.eval()
            for _ in range(a.steps):
                obs, o63, lab, walk = rollout_step(obs, beta, a.explore, True)
                O.append(o63)
                L.append(lab)
                Mw.append(walk)
        RB.append((torch.cat(O), torch.cat(L), torch.cat(Mw)))
        del RB[: -a.replay]
        Ob = torch.cat([x[0] for x in RB])
        Lb = torch.cat([x[1] for x in RB])
        Wk = torch.cat([x[2] for x in RB])
        nmb = a.mini_batches * len(RB)  # 小批大小不变：数据多几倍，小批数就多几倍
        pw = float(Wk.float().mean())
        ww = min(3.0, max(1.0, a.mode_share / max(pw, 1e-3))) if pw < a.mode_share else 1.0
        wg = min(3.0, max(1.0, a.mode_share / max(1 - pw, 1e-3))) if (1 - pw) < a.mode_share else 1.0
        Wb = torch.where(Wk, ww, wg)
        M = Ob.shape[0]
        frac = it / max(1, a.iters)
        lr = a.lr_end + 0.5 * (a.lr - a.lr_end) * (1 + math.cos(math.pi * frac))
        for g_ in opt.param_groups:
            g_["lr"] = lr
        student.train()
        li = ls = ll = liw = lig = 0.0
        nb = a.epochs * nmb
        for _ in range(a.epochs):
            perm = torch.randperm(M, device=dev)
            for b in range(nmb):
                idx = perm[b * M // nmb : (b + 1) * M // nmb]
                o = Ob[idx]
                mu = student(o)
                wb = Wb[idx]
                err = (mu - Lb[idx]).square().sum(-1)
                l_im = (wb * err).sum() / wb.sum()
                prev = o[:, 42:60]
                l_sm = (mu - prev).square().sum(-1).mean()
                loss = l_im + a.smooth * l_sm
                if lip_w > 0.0:
                    o2 = o.clone()
                    o2[:, 42:60] += torch.randn_like(prev) * lip_s
                    l_lip = (student(o2) - mu).square().sum(-1).mean() / lip_s**2
                    loss = loss + lip_w * l_lip
                    ll += l_lip.detach().item()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                li += l_im.detach().item()
                ls += l_sm.detach().item()
                wk = Wk[idx]
                liw += err[wk].detach().mean().item() if wk.any() else 0.0
                lig += err[~wk].detach().mean().item() if (~wk).any() else 0.0
        if it % 10 == 0:
            lines, res = summary(
                it,
                extra=f"{(time.time() - t0) / 60:6.1f} min  模仿 {li / nb:.4f}（行走 {liw / nb:.4f} 起身 "
                f"{lig / nb:.4f}）lip {ll / nb:.3f}  beta {beta:.2f}  ",
            )
            log("\n".join(lines))
            for k_, v_ in dict(
                imitation=li / nb,
                im_walk=liw / nb,
                im_getup=lig / nb,
                smooth=ls / nb,
                lip=ll / nb,
                beta=beta,
                lr=lr,
                walk_frac=res["walk_frac"],
                fall_per_walk_min=res["fall_per_walk_min"],
                fall_spont=res["fall_spont"],
                trk_vx=res["track"][0],
                trk_wz=res["track"][2],
            ).items():
                tbw.add_scalar(f"standup/{k_}", v_, it)
            for k_, v_ in res["getup_success"].items():
                tbw.add_scalar(f"getup/{k_}", v_[0], it)
            S.clear()
            S.update(new_stats())
        if it > 0 and (it % a.save_interval == 0 or it == a.iters):
            path = a.run_dir / f"model_{it}.pt"
            save_student(student, it, a, path)
            err = export_onnx(student, path.with_suffix(".onnx"))
            log(f"[standup] saved {path.name} + onnx（onnx vs torch {err:.1e}）")
        if (a.run_dir / "STOP").exists():
            stopped = (a.run_dir / "STOP").read_text().strip() or "STOP"
            save_student(student, it, a, a.run_dir / f"model_{it}.pt")
            log(f"[standup] STOP 文件，早停于第 {it} 轮：{stopped}")
            break
    if stopped is None:
        final = a.run_dir / f"model_{a.iters}"
        shutil.copyfile(final.with_suffix(".pt"), a.run_dir / "standup.pt")
        shutil.copyfile(final.with_suffix(".onnx"), a.run_dir / "standup.onnx")
    (a.run_dir / "status.json").write_text(
        json.dumps({"status": "stopped" if stopped else "trained", "stop_reason": stopped}, ensure_ascii=False)
    )
    tbw.close()
    logf.close()
    env.close()


if __name__ == "__main__":
    main()
