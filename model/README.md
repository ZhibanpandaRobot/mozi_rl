# MOZI V1.1 Robot Model & Policy Contract

This directory contains the **MOZI V1.1 (`moziv1.1-1128`)** robot description used by walk, stand-up, SuperMimic training, motion retargeting, and Sim2Sim verification. It is the only robot model in this repository.

```text
model/
├── mjcf/
│   ├── robot_moziv1.1.xml           # MuJoCo robot definition (19 hinge DoF, 1.111 kg)
│   └── scene_moziv1.1.xml           # Floor + lighting wrapper for preview/replay
├── urdf/
│   └── MOZI_V1.1_1128.SLDASM.urdf   # CAD-exported URDF source
└── meshes/
    └── *.STL                        # Link collision/visual meshes (35 MB)
```

`robot_moziv1.1.xml` is built from `urdf/MOZI_V1.1_1128.SLDASM.urdf` with all link masses and inertias scaled to the measured 1.111 kg. The walk joint names, HOME pose and action bounds live in `rl/tasks/walk/robot.py`; the stand-up start pose lives in `rl/tasks/standup/assets/robot_standup.json` (regenerate it with `python -m rl.tasks.standup.calibrate` after changing the MJCF).

> **Do not rename mesh or URDF files individually.** File names are referenced directly by the URDF and MJCF. Any rename must update meshes, URDF, MJCF, `rl/tasks/supermimic/configs/asset_cfg.py`, and regression tests together.

---

## 1. Joint Orders, HOME Pose & Action Contract

MOZI V1.1 has **19 actuated hinge joints** (`dof = 19`, mass `1.111 kg`), and SuperMimic uses an **all-zero HOME pose** (`0.0 rad` for every joint), physics step `dt = 0.004 s` (250 Hz), `decimation = 5`, and policy rate `50 Hz` (`policy_dt = 0.02 s`).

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
- **Actuator profile:** `bam/hd1910M.json` (HD1910M BAM M6). **Do not mix** this 19-DoF HD1910M contract with the legacy HD1910 (`bam/1910_m6.json`) walk/stand-up tasks.
- **Policy descriptor contract:** Exports write `policy.onnx` + `policy.json` (`schema: mozi.policy/v2`, SHA-256 bound) + `policy_contract.json`. `mozi_runtime` validates the hash, joint names, observation width, control period, and optional per-joint RAM gains (`kp_fw_per_joint`) before loading.

Verify the compiled MJCF, inertia, zero-pose self-contact, and joint limits at any time with:

```bash
python -m rl.tasks.supermimic.robot
```
