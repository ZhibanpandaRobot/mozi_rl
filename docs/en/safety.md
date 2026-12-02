# Safety Guide

[中文](../zh/安全指南.md) · [Documentation index](index.md) · [Security policy](../../SECURITY.md)

MOZI is a physical bipedal humanoid robot with 19 motorized servo joints. Incorrect policies, inverted joint signs, mismatched actuator parameters, or untrusted input files can cause falls, pinching, servo overheating, or software compromise.

---

## 1. Real-Hardware Safety Rules

1. **Simulation success does not guarantee real-hardware safety.** Passing MuJoCo playback or `--stress` checks reduces risk but never replaces physical inspection and supervised bring-up.
2. **Always provide an independent hardware power cutoff.** Software disarm (`Esc` in the board Web UI) is **not** a hardware emergency stop. Keep a reachable physical battery/supply cutoff switch ready whenever servos are powered.
3. **Support or suspend the robot during initial tests.** Before running any newly trained or modified policy on the ground, verify joint directions, zero offsets, mechanical travel, and gains on a stand or gantry with legs unloaded.
4. **Verify configuration alignment before every deploy:**
   - Confirm joint names, physical servo IDs, direction signs, and zero offsets match the target robot (`mozi_runtime/docs/en/deployment.md`).
   - Confirm the actuator profile (`bam/1910_hd1910A_sts3215.json` vs. legacy HD1910) and per-joint RAM gain settings match the physical servos. Never deploy an HD1910 policy onto STS3215 hardware or vice versa.
   - Keep clear floor space around the robot and monitor servo temperatures and battery voltage (`2S LiPo`).
5. **Respect task maturity boundaries.** Historical `standup` and legacy `walk` (HD1910) tasks are **not** validated end-to-end on the current MOZI V1.0 UNO Q runtime. Do not power or run unvalidated tasks without robot-specific soft limits and supervision.

---

## 2. Untrusted Files & Model Security

1. **`.pkl` motion inputs (`pickle`):** `tools/retarget_core/loaders.py` loads `.pkl` files with Python's `pickle.load()`, which can execute arbitrary Python code on crafted inputs. **Only load `.pkl` files from trusted sources.** Prefer `.npz` (loaded with `allow_pickle=False`) or `.bvh` when exchanging files from external sources.
2. **Pretrained checkpoints (`weights_only=False`):** The optional GVHMR video retargeting pipeline loads upstream PyTorch checkpoints inside a scoped `try/finally` wrapper using `weights_only=False`. **Only run video retargeting with trusted upstream checkpoints**, and do not run unknown motion files or checkpoints in privileged/sensitive environments.
3. **Checksums and provenance:** Keep `policy.json` (`onnx.sha256`), `policy_contract.json`, and `sim2real_stress_report.json` together when moving models between machines; `mozi_runtime/tools/deploy_policy.py` verifies SHA-256 bindings before publishing.
4. **Reporting vulnerabilities:** Do not publish exploitable flaws, device credentials, or private network details in public GitHub issues. Follow [SECURITY.md](../../SECURITY.md).
