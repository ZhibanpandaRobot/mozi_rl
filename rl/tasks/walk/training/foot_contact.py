"""Foot contact fix and foot friction range for the walk environment (``--foot-friction``).

Why: the upstream velocity environment gives the foot geoms condim 3 / priority 1 only for names matching
'^(left|right)_foot_collision$', but the feet are named '*_foot_collision_1' (robot.xml and the MZ_Panda MJCF), so
they fall through to '.*_collision' -> condim 1, priority 0.  The terrain has condim 3, priority 0, friction 1.0, and
with equal priorities MuJoCo uses max(foot, terrain) friction: the foot_friction randomization U(0.3, 1.2) acted as
1.0-1.2 only (low friction was never trained).  Here the foot geoms get priority 1 (their own friction is used) and
condim 3 (tangential friction; with priority 1 a condim-1 foot would make the contact frictionless), and the
'foot_friction' event (mode startup, operation abs, shared_random: one value per env for both feet) samples RANGE.
Torsional / rolling friction stay off (condim 3), as before.
The upstream environment definition is not modified.
"""

from dataclasses import replace

FOOT = r"^(left|right)_foot_collision(_\d+)?$"


# Bimodal profile (--foot-friction-profile bimodal, K16b): the user measured the foot / floor friction on the two real
# floors as ~0.8 and ~1.3 (2026-11-12).  Instead of U(LO, HI) over 0.3-2.0 (a third of the envs below 0.85, so the
# policy budgets for floors it never meets) most episodes sit near the two measured values; a uniform tail over
# [LO, HI] keeps some robustness.  Sampled per EPISODE (reset), not once per env at startup.
BIMODAL = dict(
    peaks=((0.4, 0.8, 0.08, 0.6, 1.0), (0.4, 1.3, 0.1, 1.1, 1.5)), tail=0.2
)  # (weight, mean, sd, clip lo, hi)

# Measured floors (2026-11-16): equal probability, with strict physical bounds.
# Truncation is sampled by inverse CDF, not clamping normals into endpoint masses.
MEASURED_RANGE = (0.8, 1.3)
MEASURED_BIMODAL = dict(weights=(0.5, 0.5), centers=(0.8, 1.3), stds=(0.05, 0.05), bounds=MEASURED_RANGE, tail=0.0)


def _measured_bimodal_sample(lo, hi, shape, device):
    import math

    import torch

    lo = torch.as_tensor(lo, device=device, dtype=torch.float32)
    hi = torch.as_tensor(hi, device=device, dtype=torch.float32)
    component = torch.rand(shape, device=device) >= MEASURED_BIMODAL["weights"][0]
    mu = torch.where(component, MEASURED_BIMODAL["centers"][1], MEASURED_BIMODAL["centers"][0])
    sd = torch.where(component, MEASURED_BIMODAL["stds"][1], MEASURED_BIMODAL["stds"][0])
    cdf_lo = 0.5 * (1 + torch.erf((lo - mu) / (sd * math.sqrt(2))))
    cdf_hi = 0.5 * (1 + torch.erf((hi - mu) / (sd * math.sqrt(2))))
    u = cdf_lo + (cdf_hi - cdf_lo) * torch.rand(shape, device=device)
    eps = torch.finfo(torch.float32).eps
    result = mu + sd * math.sqrt(2) * torch.erfinv((2 * u - 1).clamp(-1 + eps, 1 - eps))
    return result.clamp(min=lo, max=hi)


def measured_distribution():
    from mjlab.envs.mdp.dr import Distribution

    return Distribution(name="foot_friction_measured_bimodal_v1", sample=_measured_bimodal_sample)


def _bimodal_sample(lo, hi, shape, device):
    import torch

    lo = torch.as_tensor(lo, device=device, dtype=torch.float32)
    hi = torch.as_tensor(hi, device=device, dtype=torch.float32)
    out = lo + (hi - lo) * torch.rand(shape, device=device)  # tail U(LO, HI)
    u = torch.rand(shape, device=device)
    edge = 0.0
    for w, mu, sd, a, b in BIMODAL["peaks"]:
        m = (u >= edge) & (u < edge + w)
        edge += w
        out = torch.where(m, (mu + sd * torch.randn(shape, device=device)).clamp(a, b), out)
    return out


def configure(cfg, friction_range, profile=None):
    lo, hi = (float(x) for x in friction_range)
    if not 0.0 < lo <= hi:
        raise ValueError(f"foot friction range must be 0 < lo <= hi, got {friction_range}")
    if profile not in (None, "bimodal", "measured-bimodal"):
        raise ValueError(f"unknown foot friction profile {profile!r}")
    if profile == "measured-bimodal" and (lo, hi) != MEASURED_RANGE:
        raise ValueError(f"measured-bimodal requires {MEASURED_RANGE}, got {(lo, hi)}")
    ent = cfg.scene.entities["robot"]
    cols = list(ent.collisions)
    c = cols[0]
    cols[0] = replace(c, condim={FOOT: 3, r".*_collision": 1}, priority={FOOT: 1}, friction={FOOT: (1.0,)})
    ent.collisions = tuple(cols)
    ev = cfg.events["foot_friction"]
    ev.params.update(ranges=(lo, hi), operation="abs", shared_random=True)
    if profile == "bimodal":
        from mjlab.envs.mdp.dr import Distribution

        ev.params["distribution"] = Distribution(name="foot_friction_bimodal", sample=_bimodal_sample)
        ev.mode = "reset"
    elif profile == "measured-bimodal":
        ev.params["distribution"] = measured_distribution()
        ev.mode = "reset"
    return cfg


def summary(friction_range, profile=None):
    return dict(
        foot_geoms=FOOT,
        condim=3,
        priority=1,
        friction_range=list(friction_range),
        operation="abs",
        shared_random=True,
        mode="reset" if profile else "startup",
        profile=profile,
        bimodal=BIMODAL if profile == "bimodal" else None,
        measured_bimodal=MEASURED_BIMODAL if profile == "measured-bimodal" else None,
        note="terrain friction 1.0 / priority 0 no longer dominates",
    )
