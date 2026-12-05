# Actuator parameters

[中文](../docs/zh/执行器参数.md)

[`hd1910M.json`](hd1910M.json) provides the BAM M6 HD1910M calibration for walk, standup and SuperMimic. Training source snapshots include this file.

Its `"actuator": "hd1910M"` key is not built into BAM. [`rl/core/bam_hd1910m.py`](../rl/core/bam_hd1910m.py) registers it by matching the control-law constants (`vin` 7.4 V, `kp` 32, `error_gain` 0.166, `max_pwm` 0.97) in BAM's actuator table. Import that module before calling `bam.model.load_model` on this file.
