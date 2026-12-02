# MOZI V1.0 Robot Model & Policy Contract

This directory contains the active **MOZI V1.0 (`moziv1.0-1119-zero`)** robot description used across SuperMimic training, velocity tracking, motion retargeting, and Sim2Sim verification.

```text
model/
├── mjcf/
│   ├── robot_moziv1.0.xml           # Primary MuJoCo robot definition (19 hinge DoF)
│   └── scene.xml                    # Floor + lighting wrapper for preview/replay
├── urdf/
│   └── MOZI-V1.0-1119-1801.SLDASM.urdf  # CAD-exported URDF source
└── meshes/
    └── *.STL                        # Link collision/visual meshes (34 MB)
```

> **Historical CAD Export Filenames (Do Not Rename Individually):**
> `model/meshes/rright_hip_roll.STL` (leading double `r`) and `model/urdf/MOZI-V1.0-1119-1801.SLDASM.urdf` (timestamped SolidWorks export name) are original CAD export names referenced directly by both the URDF and MJCF. **Never rename a single `.STL` or `.urdf` file in isolation**—any future cleanup must update meshes, URDF, MJCF, `rl/tasks/supermimic/configs/asset_cfg.py`, and regression tests together.

---

## 1. Joint Orders, HOME Pose & Action Contract

MOZI V1.0 has **19 actuated hinge joints** (`dof = 19`, nominal mass `~1.16 kg`), all with an **all-zero HOME pose** (`0.0 rad` for every joint), physics step `dt = 0.004 s` (250 Hz), `decimation = 5`, and policy rate `50 Hz` (`policy_dt = 0.02 s`).

Training/ONNX export uses **Policy A-order**, MuJoCo MJCF uses **Tree C-order**, and the UNO Q firmware uses **Bridge servo-ID order**. All boundaries map **by joint name** (never hardcode indices across boundaries).

| Policy A-idx | Joint Name | Group | Action Scale (rad) | MJCF Tree C-idx |
| --- | --- | --- | --- | --- |
| 0 | `head` | Upper | 0.25 | 0 |
| 1 | `right_shoulder_pitch` | Upper | 1.05 | 1 |
| 2 | `right_shoulder_roll` | Upper | 1.05 | 2 |
| 3 | `right_elbow` | Upper | 0.55 | 3 |
| 4 | `right_hip_yaw` | Leg | 0.55 | 6 |
| 5 | `right_hip_roll` | Leg | 0.60 | 5 |
| 6 | `right_hip_pitch` | Leg | 0.55 | 4 |
| 7 | `right_knee` | Leg | 0.75 | 7 |
| 8 | `right_ankle_pitch` | Leg | 0.35 | 8 |
| 9 | `right_ankle_roll` | Leg | 0.20 | 9 |
| 10 | `left_shoulder_pitch` | Upper | 1.05 | 10 |
| 11 | `left_shoulder_roll` | Upper | 1.05 | 11 |
| 12 | `left_elbow` | Upper | 0.55 | 12 |
| 13 | `left_hip_yaw` | Leg | 0.55 | 15 |
| 14 | `left_hip_roll` | Leg | 0.60 | 14 |
| 15 | `left_hip_pitch` | Leg | 0.55 | 13 |
| 16 | `left_knee` | Leg | 0.75 | 16 |
| 17 | `left_ankle_pitch` | Leg | 0.35 | 17 |
| 18 | `left_ankle_roll` | Leg | 0.20 | 18 |

- **Action clip:** `[-3.0, +3.0]` in policy action space (`target_q = HOME + action * action_scale`).
- **Actuator profile:** `bam/1910_hd1910A_sts3215.json` (STS3215 BAM M6). **Do not mix** this 19-DoF STS3215 contract with the legacy HD1910 (`bam/1910_m6.json`) walk/stand-up tasks.
- **Policy descriptor contract:** Exports write `policy.onnx` + `policy.json` (`schema: mozi.policy/v2`, SHA-256 bound) + `policy_contract.json`. `mozi_runtime` validates the hash, joint names, observation width, control period, and optional per-joint RAM gains (`kp_fw_per_joint`) before loading.

Verify the compiled MJCF, inertia, zero-pose self-contact, and joint limits at any time with:

```bash
python -m rl.tasks.supermimic.robot
```
