"""MOZI V1.0 model loader and MJCF-aligned URDF generator for PyRoki."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MJCF = REPO_ROOT / "model/mjcf/robot_moziv1.0.xml"
DEFAULT_SCENE = REPO_ROOT / "model/mjcf/scene_moziv1.0.xml"

# Exact 19-DOF MJCF tree order (C order, matching rl.tasks.supermimic.robot.TREE_JOINTS).
MOZIV1_JOINT_NAMES: tuple[str, ...] = (
    "head",
    "right_shoulder_pitch",
    "right_shoulder_roll",
    "right_elbow",
    "right_hip_pitch",
    "right_hip_roll",
    "right_hip_yaw",
    "right_knee",
    "right_ankle_pitch",
    "right_ankle_roll",
    "left_shoulder_pitch",
    "left_shoulder_roll",
    "left_elbow",
    "left_hip_pitch",
    "left_hip_roll",
    "left_hip_yaw",
    "left_knee",
    "left_ankle_pitch",
    "left_ankle_roll",
)

MOZIV1_HOME_DEG: dict[str, float] = {
    "head": 0.0,
    "right_shoulder_pitch": 0.0,
    "right_shoulder_roll": -8.0,
    "right_elbow": 0.0,
    "right_hip_pitch": -4.0,
    "right_hip_roll": -2.0,
    "right_hip_yaw": 0.0,
    "right_knee": 8.0,
    "right_ankle_pitch": -4.0,
    "right_ankle_roll": 2.0,
    "left_shoulder_pitch": 0.0,
    "left_shoulder_roll": 8.0,
    "left_elbow": 0.0,
    "left_hip_pitch": -4.0,
    "left_hip_roll": 2.0,
    "left_hip_yaw": 0.0,
    "left_knee": 8.0,
    "left_ankle_pitch": -4.0,
    "left_ankle_roll": -2.0,
}

MOZIV1_STAND_DEG: dict[str, float] = {
    "head": 0.0,
    "right_shoulder_pitch": 0.0,
    "right_shoulder_roll": 0.0,
    "right_elbow": 0.0,
    "right_hip_pitch": 0.0,
    "right_hip_roll": 0.0,
    "right_hip_yaw": 0.0,
    "right_knee": 0.0,
    "right_ankle_pitch": 0.0,
    "right_ankle_roll": 0.0,
    "left_shoulder_pitch": 0.0,
    "left_shoulder_roll": 0.0,
    "left_elbow": 0.0,
    "left_hip_pitch": 0.0,
    "left_hip_roll": 0.0,
    "left_hip_yaw": 0.0,
    "left_knee": 0.0,
    "left_ankle_pitch": 0.0,
    "left_ankle_roll": 0.0,
}

VIRTUAL_LANDMARKS: dict[str, tuple[str, tuple[float, float, float]]] = {
    "chest_anchor": ("trunk", (0.026, 0.0, 0.025)),
    "head_tip": ("head", (0.008, 0.0, 0.045)),
    "right_wrist_tip": ("right_elbow", (-0.0145, 0.0, -0.082)),
    "left_wrist_tip": ("left_elbow", (-0.0145, 0.0, -0.082)),
    "right_foot_sole": ("foot", (0.021675, 0.0, -0.0275)),
    "left_foot_sole": ("foot_2", (0.021675, 0.0, -0.0275)),
}

ROBOT_LANDMARK_LINKS: tuple[str, ...] = (
    "trunk",
    "chest_anchor",
    "head_tip",
    "right_hip_roll",
    "right_knee",
    "right_foot_sole",
    "left_hip_roll",
    "left_knee",
    "left_foot_sole",
    "right_shoulder_roll",
    "right_elbow",
    "right_wrist_tip",
    "left_shoulder_roll",
    "left_elbow",
    "left_wrist_tip",
)

SOLE_X_MIN = -0.0285
SOLE_X_MAX = 0.0719
SOLE_Y_HALF = 0.0250
SOLE_Z = -0.0275


@dataclass(frozen=True)
class MoziV1Model:
    mjcf_path: Path
    scene_path: Path
    aligned_urdf_xml: bytes
    joint_names: tuple[str, ...]
    body_names: tuple[str, ...]
    joint_limits: np.ndarray
    soft_limits: np.ndarray
    home_q: np.ndarray
    home_root_z: float
    home_landmarks: dict[str, np.ndarray]
    stand_q: np.ndarray
    stand_root_z: float
    stand_landmarks: dict[str, np.ndarray]
    body_masses: np.ndarray
    body_local_coms: np.ndarray
    total_mass: float


def build_aligned_urdf_bytes(mjcf_path: Path = DEFAULT_MJCF) -> bytes:
    """Translate robot_moziv1.0.xml into an in-memory URDF aligned to < 1e-7 m FK error."""
    mjcf_path = Path(mjcf_path).resolve()
    root = ET.parse(mjcf_path).getroot()
    compiler = root.find("compiler")
    meshdir_abs = (mjcf_path.parent / (compiler.get("meshdir", "../meshes/") if compiler is not None else "../meshes/")).resolve()

    mesh_files = {
        m.attrib["name"]: str((meshdir_abs / m.attrib["file"]).resolve())
        for m in root.findall("./asset/mesh")
        if "name" in m.attrib and "file" in m.attrib
    }
    urdf_root = ET.Element("robot", name="moziv1.0_aligned")

    def add_body(body_el: ET.Element, parent_name: str | None) -> None:
        bname = body_el.attrib["name"]
        link_el = ET.SubElement(urdf_root, "link", name=bname)
        inertial_el = body_el.find("inertial")
        if inertial_el is not None:
            u_in = ET.SubElement(link_el, "inertial")
            ET.SubElement(u_in, "origin", xyz=inertial_el.get("pos", "0 0 0"), rpy="0 0 0")
            ET.SubElement(u_in, "mass", value=inertial_el.get("mass", "0.001"))
            d = [float(x) for x in inertial_el.get("diaginertia", "1e-5 1e-5 1e-5").split()]
            ET.SubElement(u_in, "inertia", ixx=f"{d[0]:.9g}", ixy="0", ixz="0", iyy=f"{d[1]:.9g}", iyz="0", izz=f"{d[2]:.9g}")

        added_groups: set[str] = set()
        for geom_el in body_el.findall("geom"):
            mname, grp = geom_el.get("mesh"), geom_el.get("group", "")
            if mname in mesh_files and grp in ("2", "3") and grp not in added_groups:
                tag = "visual" if grp == "2" else "collision"
                sub = ET.SubElement(link_el, tag)
                ET.SubElement(sub, "origin", xyz=geom_el.get("pos", "0 0 0"), rpy="0 0 0")
                ET.SubElement(ET.SubElement(sub, "geometry"), "mesh", filename=mesh_files[mname])
                added_groups.add(grp)

        if parent_name is not None:
            joint_el = body_el.find("joint")
            assert joint_el is not None
            lo_s, hi_s = joint_el.get("range", "-3.14159 3.14159").split()
            u_j = ET.SubElement(urdf_root, "joint", name=joint_el.attrib["name"], type="revolute")
            ET.SubElement(u_j, "parent", link=parent_name)
            ET.SubElement(u_j, "child", link=bname)
            ET.SubElement(u_j, "origin", xyz=body_el.get("pos", "0 0 0"), rpy="0 0 0")
            ET.SubElement(u_j, "axis", xyz=joint_el.get("axis", "0 0 1"))
            ET.SubElement(u_j, "limit", lower=lo_s, upper=hi_s, effort="2.5", velocity="5.0")

        for child in body_el.findall("body"):
            add_body(child, bname)

    trunk_el = root.find("./worldbody/body")
    assert trunk_el is not None
    add_body(trunk_el, None)

    for vname, (parent_link, offset) in VIRTUAL_LANDMARKS.items():
        ET.SubElement(urdf_root, "link", name=vname)
        u_j = ET.SubElement(urdf_root, "joint", name=f"{vname}_fixed", type="fixed")
        ET.SubElement(u_j, "parent", link=parent_link)
        ET.SubElement(u_j, "child", link=vname)
        ET.SubElement(u_j, "origin", xyz=" ".join(f"{float(v):.9g}" for v in offset), rpy="0 0 0")

    ET.indent(urdf_root, space="  ")
    return ET.tostring(urdf_root, encoding="utf-8", xml_declaration=True)


def _grounded_pose_landmarks(
    mj_model: mujoco.MjModel,
    mj_data: mujoco.MjData,
    joint_names: tuple[str, ...],
    q: np.ndarray,
) -> tuple[float, dict[str, np.ndarray]]:
    mj_data.qpos[:] = 0.0
    mj_data.qpos[3] = 1.0
    for name, val in zip(joint_names, q):
        mj_data.qpos[mj_model.joint(name).qposadr[0]] = val
    mujoco.mj_forward(mj_model, mj_data)

    r_z = float(mj_data.site_xpos[mj_model.site("right_foot").id][2])
    l_z = float(mj_data.site_xpos[mj_model.site("left_foot").id][2])
    root_z = -min(r_z, l_z)
    mj_data.qpos[2] = root_z
    mujoco.mj_forward(mj_model, mj_data)

    landmarks: dict[str, np.ndarray] = {}
    for lm in ROBOT_LANDMARK_LINKS:
        if lm in VIRTUAL_LANDMARKS:
            parent_name, local_off = VIRTUAL_LANDMARKS[lm]
            bid = mj_model.body(parent_name).id
            landmarks[lm] = (mj_data.xpos[bid] + mj_data.xmat[bid].reshape(3, 3) @ np.asarray(local_off)).copy()
        else:
            landmarks[lm] = mj_data.xpos[mj_model.body(lm).id].copy()
    return root_z, landmarks


def load_moziv1_model(
    mjcf_path: Path = DEFAULT_MJCF,
    scene_path: Path = DEFAULT_SCENE,
) -> MoziV1Model:
    mjcf_path = Path(mjcf_path).resolve()
    scene_path = Path(scene_path).resolve()
    aligned_urdf_xml = build_aligned_urdf_bytes(mjcf_path)

    mj_model = mujoco.MjModel.from_xml_path(str(mjcf_path))
    mj_data = mujoco.MjData(mj_model)

    joint_names = tuple(mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(1, mj_model.njnt))
    body_names = tuple(mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_BODY, b) for b in range(1, mj_model.nbody))
    joint_limits = np.array([mj_model.jnt_range[j] for j in range(1, mj_model.njnt)], dtype=np.float64)

    margin = math.radians(5.0)
    soft_limits = np.array(
        [
            [lo + margin if lo < -margin else lo, hi - margin if hi > margin else hi]
            if (lo + margin if lo < -margin else lo) < (hi - margin if hi > margin else hi)
            else [lo, hi]
            for lo, hi in joint_limits
        ],
        dtype=np.float64,
    )

    home_q = np.clip(
        [math.radians(MOZIV1_HOME_DEG[n]) for n in joint_names],
        joint_limits[:, 0] + 1e-4,
        joint_limits[:, 1] - 1e-4,
    )
    stand_q = np.clip(
        [math.radians(MOZIV1_STAND_DEG[n]) for n in joint_names],
        joint_limits[:, 0] + 1e-4,
        joint_limits[:, 1] - 1e-4,
    )
    home_root_z, home_landmarks = _grounded_pose_landmarks(mj_model, mj_data, joint_names, home_q)
    stand_root_z, stand_landmarks = _grounded_pose_landmarks(mj_model, mj_data, joint_names, stand_q)

    body_masses = mj_model.body_mass[1:].copy()
    return MoziV1Model(
        mjcf_path=mjcf_path,
        scene_path=scene_path,
        aligned_urdf_xml=aligned_urdf_xml,
        joint_names=joint_names,
        body_names=body_names,
        joint_limits=joint_limits,
        soft_limits=soft_limits,
        home_q=home_q,
        home_root_z=home_root_z,
        home_landmarks=home_landmarks,
        stand_q=stand_q,
        stand_root_z=stand_root_z,
        stand_landmarks=stand_landmarks,
        body_masses=body_masses,
        body_local_coms=mj_model.body_ipos[1:].copy(),
        total_mass=float(np.sum(body_masses)),
    )
