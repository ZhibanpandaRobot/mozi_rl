"""HLS1910 actuator profile: the single source for every HLS1910 setting in this subproject.

BAM params: bam/1910_hd1910A_sts3215.json (model m6, STS3215 control law).
Firmware P gain 5, battery 7.4-8.0 V, sag floor 7.0 V; max_velocity 100 in
that JSON effectively disables goal slew. No firmware current limiter is added.
This profile is independent of the historical zero-HOME walk HD1910 control law.
"""
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
# The migrated tasks use one explicit parameter file, independent of shell state.
#   1910_hd1910A (2026-11-12, training_log §72): user-provided "hd1910" fit loaded with the sts3215 law as-is
#   (no error_gain_ratio -> 1.0; max_velocity 100 added like 1910_m6).  Hung open-loop replay matches the real robot
#   per joint within ~5 ms / 0.03 gain (1910_m6: 12-15 ms / 0.11).  Static stiffness at Kp 5 / 7.7 V 1.22 Nm/rad.
BAM_PARAMS = '1910_hd1910A'
JSON = Path(__file__).resolve().parents[2] / 'bam/1910_hd1910A_sts3215.json'

NAME = 'hls1910'
KP_FW = 5.0
VIN_NOMINAL = 7.7                  # mid of the sampled battery range
VIN_RANGE = (7.4, 8.0)
VIN_MIN = 7.0
SAG_NOMINAL, SAG_RANGE = 0.12, (0.05, 0.2)    # V/Nm battery sag
MAX_PWM = 0.97                     # bam.feetech.STS3215Actuator


def params():
    import json
    return json.loads(JSON.read_text())


def torque_available(w, vin=VIN_NOMINAL, derate=0.7):
    """Output-side torque envelope at full duty, including back-EMF and a friction/margin derating."""
    p = params(); kt, R = p['kt'], p['R']
    return derate * np.maximum(kt * (MAX_PWM * vin - kt * np.abs(w)) / R, 0.0)


def summary(vin=VIN_NOMINAL):
    p = params(); kt, R = p['kt'], p['R']
    return dict(stall_Nm=kt * MAX_PWM * vin / R, no_load_rad_s=MAX_PWM * vin / kt,
                peak_power_W=(MAX_PWM * vin) ** 2 / (4 * R), kt=kt, R=R, vin=vin)
