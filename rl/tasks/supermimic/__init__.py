"""Self-contained SuperMimic task plugin for MOZI.

Keep package import lightweight: do not import torch, mujoco, mjlab, or
zero-HOME HD1910 modules at top level.
"""

TASK_NAME = "supermimic"
CONTRACT_VERSION = "mozi-supermimic-v1"
DEFAULT_ROBOT = "moziv1.1"
