"""Final walk diagnostics components; state belongs to one recipe instance."""

import math
from . import action_bound


class DiagnosticsTerms:
    def validate_contacts(_recipe, env):
        if _recipe.contact_state["probed"]:
            return
        _recipe.contact_state["probed"] = True
        m = env.sim.mj_model
        soles, terrain, names = _recipe.contact_geom_ids(env)
        env._walk_contact_model = {
            names[g] or f"geom{g}": dict(
                condim=int(m.geom_condim[g]),
                priority=int(m.geom_priority[g]),
                friction=[round(float(x), 5) for x in m.geom_friction[g]],
            )
            for g in soles + terrain
        }
        for g in soles:
            assert int(m.geom_condim[g]) == 4, f"--torsion: sole {names[g]} condim {m.geom_condim[g]} != 4"
        for g in terrain:
            assert int(m.geom_priority[soles[0]]) > int(m.geom_priority[g]) or int(m.geom_condim[g]) <= 4, (
                "terrain would override the sole contact"
            )

    def slow_metrics(_recipe, env):
        import torch

        s = _recipe.step_state(env)
        k = _recipe.straight_forward(s, *_recipe.cfg.slow_gait.metric_band)
        if not bool(k.any()):
            return
        v = _recipe._ema(env)[:, 0]
        c = s["cmd"][:, 0]
        log = env.extras.setdefault("log", {})
        log["Metrics/slow_ratio"] = (v[k] / c[k]).mean()
        log["Metrics/slow_over"] = (v[k] - c[k]).mean()
        log["Metrics/slow_frac"] = k.float().mean()
        e = s["ev_dt"][k]
        e = e[~torch.isnan(e)]
        if e.numel():
            log["Metrics/slow_step_dt"] = e.mean()
            log["Metrics/slow_cadence"] = 1.0 / e.mean()

    def install(_recipe, env, *args, **kwargs):
        import torch

        term = action_bound._install(env, *args, **kwargs)
        if getattr(term, "_probe_installed", False):
            return term
        term._probe_installed = True
        term._probe_steps = 0
        for name in ("_probe_saturation", "_probe_excess", "_probe_raw_abs", "_probe_beyond_soft", "_probe_near_hard"):
            setattr(term, name, torch.zeros(18, device=env.device))
        from rl.tasks.walk.training.joint_limits import hard_rad, soft_rad

        robot = env.scene["robot"]
        soft = soft_rad("current")
        hard = hard_rad("current")
        inf = float("inf")
        near = math.radians(_recipe.cfg.near_hard_deg)
        joint_ids = robot.find_joints(list(term._bound_names), preserve_order=True)[0]
        t = lambda vals: torch.tensor(vals, device=env.device)
        s_lo = t([soft.get(n, (-inf, inf))[0] for n in term._bound_names])
        s_hi = t([soft.get(n, (-inf, inf))[1] for n in term._bound_names])
        h_lo = t([hard.get(n, (-inf, inf))[0] for n in term._bound_names])
        h_hi = t([hard.get(n, (-inf, inf))[1] for n in term._bound_names])

        def observe(action, bounded):
            lo, hi = term._bound
            raw = action
            term._probe_steps += 1
            term._probe_saturation += ((raw < lo) | (raw > hi)).float().mean(0)
            term._probe_excess += (raw - bounded).square().mean(0)
            term._probe_raw_abs += raw.abs().mean(0)
            q = robot.data.joint_pos[:, joint_ids]
            term._probe_beyond_soft += ((q < s_lo) | (q > s_hi)).float().mean(0)
            term._probe_near_hard += ((q < h_lo + near) | (q > h_hi - near)).float().mean(0)

        term._action_observer = observe
        return term
