"""Settled start-state library (standup/fallen.py output) on the GPU: sampling and writing states into the simulation.

Shared by the recovery task (any pose -> four-point) and the stand-up task (--start-lib: settled near-four-point starts).
"""

import math

import numpy as np
import torch
from mjlab.utils.lab_api.math import quat_from_euler_xyz, quat_mul

from . import assets


class Library:
    def __init__(self, env, robot):
        path = assets.MODEL_DIR / f"{robot}_fallen.npz"
        if not path.exists():
            raise FileNotFoundError(f"{path} missing: run  python -m standup.fallen --robot {robot}  first")
        z = np.load(path)
        dev = env.device
        r = env.scene["robot"]
        names = [str(x) for x in z["names"]]
        col = {n: i for i, n in enumerate(names)}
        q = np.zeros((len(z["q"]), len(r.joint_names)), np.float32)  # robot joint order; hidden gap joints 0
        for j, n in enumerate(r.joint_names):
            if n in col:
                q[:, j] = z["q"][:, col[n]]
        self.cats = [str(x) for x in z["cats"]]
        self.classes = [str(x) for x in z["classes"]]
        self.q = torch.tensor(q, device=dev)
        self.z = torch.tensor(z["root_pos"][:, 2], dtype=torch.float32, device=dev)
        self.quat = torch.tensor(z["root_quat"], dtype=torch.float32, device=dev)
        self.cat = torch.tensor(z["cat"], dtype=torch.long, device=dev)
        self.cls = torch.tensor(z["cls"], dtype=torch.long, device=dev)
        mag = np.nan_to_num(z["mag"], nan=1e9)
        self.mag = torch.tensor(mag, dtype=torch.float32, device=dev)
        self.n = len(q)
        # per category index lists; near4 sorted by perturbation magnitude (filter by a maximum with searchsorted)
        self.idx = {}
        for c, name in enumerate(self.cats):
            ids = torch.nonzero(self.cat == c).squeeze(-1)
            if name == "near4":
                ids = ids[torch.argsort(self.mag[ids])]
            self.idx[name] = ids
        self.near4_mag = self.mag[self.idx["near4"]] if "near4" in self.idx else None

    def sample(self, cat, n, max_mag=None, filt=None):
        """n library rows of category `cat` (near4: magnitude <= max_mag; filt: optional bool mask over the library)."""
        ids = self.idx[cat]
        if cat == "near4" and max_mag is not None:
            ids = ids[
                : int(torch.searchsorted(self.near4_mag, torch.tensor(float(max_mag), device=ids.device), right=True))
            ]
        if filt is not None:
            ids = ids[filt[ids]]
        if len(ids) == 0:
            raise RuntimeError(f"library: no {cat} states (max_mag {max_mag})")
        return ids[torch.randint(len(ids), (n,), device=ids.device)]

    def write(self, env, env_ids, rows):
        """Write library rows into the given environments: random yaw about the world z, env origin, zero velocity."""
        r = env.scene["robot"]
        n = len(env_ids)
        dev = env.device
        r.write_joint_state_to_sim(self.q[rows], torch.zeros_like(self.q[rows]), env_ids=env_ids)
        pos = env.scene.env_origins[env_ids].clone()
        pos[:, 2] += self.z[rows]
        zero = torch.zeros(n, device=dev)
        yaw = (torch.rand(n, device=dev) * 2 - 1) * math.pi
        quat = quat_mul(quat_from_euler_xyz(zero, zero, yaw), self.quat[rows])
        r.write_root_link_pose_to_sim(torch.cat([pos, quat], -1), env_ids=env_ids)
        r.write_root_link_velocity_to_sim(torch.zeros(n, 6, device=dev), env_ids=env_ids)


def get(env, robot):
    lib = getattr(env, "_su_library", None)
    if lib is None:
        lib = env._su_library = Library(env, robot)
    return lib
