"""Pure-Python BAM actuator & latency configuration for SuperMimic on MOZI V1.0.

Single active configuration: edit the field values on `ActuatorCfg` directly
whenever you want to adjust servo Kp, battery voltage, or command delay range.
Runtime `MoziSts3215Bam` lives in `rl/tasks/supermimic/actuator.py`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path

from .asset_cfg import DECIMATION, JOINTS, LEG_JOINTS, ROOT, TREE_JOINTS


def min_action_history_len(delay_max_lag: int, decimation: int = DECIMATION) -> int:
    """Minimum WM action-history length K covering `delay_max_lag` physics substeps."""
    if delay_max_lag <= 0:
        return 1
    return max(1, math.ceil(delay_max_lag / max(1, int(decimation))) + 1)


@dataclass(frozen=True)
class ActuatorCfg:
    """BAM STS3215 (m6, D=0) actuator & command-delay configuration (edit directly)."""

    bam_json_rel_path: str = "bam/1910_hd1910A_sts3215.json"
    # Base BAM firmware Kp; per-joint nominal gains scale relative to this.
    # Real MOZI V1.0 (1.160 kg) RAM play P-only gains (EEPROM D=0 preserved -> zero derivative kick / brownout):
    #   - hip_roll        : P=20 (suppresses single-leg roll lag & outward splay)
    #   - hip_pitch & knee: P=16 (rock-solid vertical/sagittal support, proven 0 bus drops)
    #   - ankle & hip_yaw : P=14 (compliant floor impact cushion & releases stance yaw stall)
    #   - arms & head     : arms P=10, head P=8 (crisp fast dance arm tracking <16deg, low bus current)
    base_kp_fw: float = 5.0
    kp_fw_legs: float = 16.0
    kp_fw_others: float = 10.0
    use_graded_kp: bool = True
    kp_fw_hip_roll: float = 20.0
    kp_fw_hip_pitch_knee: float = 16.0
    kp_fw_ankle: float = 14.0
    kp_fw_hip_yaw: float = 14.0
    kp_fw_head: float = 8.0

    # Battery voltage and load-induced voltage sag parameters (V and V/Nm).
    # Covers 2S LiPo from low pack (~7.2 V) up to full charge (~8.4-8.5 V).
    vin_nominal: float = 8.0
    vin_range: tuple[float, float] = (7.2, 8.5)
    vin_min: float = 7.0
    sag_nominal: float = 0.12
    sag_range: tuple[float, float] = (0.05, 0.2)
    # BAM command latency in 4 ms physics substeps:
    # Real UNO Q open-loop SysID minimum sits at 20-24 ms (5-6 substeps), with tail up to ~44-48 ms.
    # Range 4..12 (16..48 ms), nominal 6 (24 ms @ 25%), plus +-1 substep (+-4 ms) causal per-tick jitter; WM K=4.
    delay_min_lag: int = 4
    delay_max_lag: int = 12
    episode_constant_delay: bool = True
    delay_nominal_lag: int | None = 6
    delay_nominal_prob: float = 0.25
    delay_step_jitter_max: int = 1

    @property
    def bam_json_path(self) -> Path:
        return ROOT / self.bam_json_rel_path

    def joint_kp_fw(self, name: str) -> float:
        """Resolve nominal BAM firmware P gain for one joint (D=0)."""
        if not self.use_graded_kp:
            return float(self.kp_fw_legs if name in LEG_JOINTS else self.kp_fw_others)
        if name.endswith("hip_roll"):
            return float(self.kp_fw_hip_roll)
        if name.endswith(("hip_pitch", "knee")):
            return float(self.kp_fw_hip_pitch_knee)
        if name.endswith(("ankle_pitch", "ankle_roll")):
            return float(self.kp_fw_ankle)
        if name.endswith("hip_yaw"):
            return float(self.kp_fw_hip_yaw)
        if name == "head":
            return float(self.kp_fw_head)
        if name in LEG_JOINTS:
            return float(self.kp_fw_legs)
        return float(self.kp_fw_others)

    def resolved_delay_nominal_lag(self) -> int:
        """Nominal delay lag in physics substeps (defaults to `delay_min_lag`, clamped to [min, max])."""
        lo, hi = int(self.delay_min_lag), int(self.delay_max_lag)
        if self.delay_nominal_lag is None:
            return lo
        return max(lo, min(hi, int(self.delay_nominal_lag)))

    def to_dict(self) -> dict:
        return asdict(self)


ACTUATOR = ActuatorCfg()


def kp_fw_per_tree_joint(
    kp_legs: float | None = None,
    kp_others: float | None = None,
    *,
    act_cfg: ActuatorCfg | None = None,
) -> tuple[float, ...]:
    """Return per-joint BAM firmware Kp in 19-DoF Tree C-order."""
    if act_cfg is not None:
        return tuple(act_cfg.joint_kp_fw(j) for j in TREE_JOINTS)
    if kp_legs is None and kp_others is None:
        return tuple(ACTUATOR.joint_kp_fw(j) for j in TREE_JOINTS)
    eff_legs = ACTUATOR.kp_fw_legs if kp_legs is None else float(kp_legs)
    eff_others = ACTUATOR.kp_fw_others if kp_others is None else float(kp_others)
    leg_set = set(LEG_JOINTS)
    return tuple(float(eff_legs if j in leg_set else eff_others) for j in TREE_JOINTS)


def kp_fw_per_policy_joint(
    kp_legs: float | None = None,
    kp_others: float | None = None,
    *,
    act_cfg: ActuatorCfg | None = None,
) -> tuple[float, ...]:
    """Return per-joint BAM firmware Kp in 19-DoF Policy A-order."""
    if act_cfg is not None:
        return tuple(act_cfg.joint_kp_fw(j) for j in JOINTS)
    if kp_legs is None and kp_others is None:
        return tuple(ACTUATOR.joint_kp_fw(j) for j in JOINTS)
    eff_legs = ACTUATOR.kp_fw_legs if kp_legs is None else float(kp_legs)
    eff_others = ACTUATOR.kp_fw_others if kp_others is None else float(kp_others)
    leg_set = set(LEG_JOINTS)
    return tuple(float(eff_legs if j in leg_set else eff_others) for j in JOINTS)
