#!/usr/bin/env python3
"""Universal URDF -> MuJoCo MJCF (XML) converter for MOZI and general URDF models.

Usage:
  1) Edit the configuration block right below and run:
       python tools/urdf2xml.py
  2) Or override any option via CLI:
       python tools/urdf2xml.py --urdf /path/to/robot.urdf --out-dir /path/to/mjcf
       python tools/urdf2xml.py --urdf /path/to/arm.urdf --out-dir /tmp/out --preset generic --fixed-base

Dependencies: standard library + numpy + mujoco (MjSpec API).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import struct
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import mujoco
import numpy as np


# ============================================================================
# Converter defaults. Override with command-line arguments.
# ============================================================================

REPO_ROOT = Path(__file__).resolve().parent.parent

# Input URDF path.
URDF_PATH = str(REPO_ROOT / "model/urdf/MOZI_V1.1_1128.SLDASM.urdf")

# Optional mesh directory. Otherwise resolve package URIs, relative paths and sibling meshes.
MESH_DIR: str | None = None

# Create this directory for the generated XML files. The default keeps conversions out of model/mjcf,
# whose robot_moziv1.1.xml is the calibrated model used for training.
OUT_DIR = str(REPO_ROOT / "rl/exports/urdf2xml")

# Output filename. None derives robot_<urdf-name>.xml.
OUT_NAME: str | None = None

# Conversion presets
# "mozi" applies MOZI body and joint names, lateral centering, IMU and foot sites, and six sensors.
# "generic" keeps the input link and joint names and material colours.
PRESET = "mozi"

# Add a free joint for floating-base robots. Disable for a fixed-base manipulator.
FLOATING_BASE = True

# Use relative mesh paths for portable models or absolute paths for a local installation.
MESH_PATH_MODE = "relative"

# Write a preview scene with a floor and lighting for mujoco.viewer.
GENERATE_SCENE = True

# Optional physical calibration. None or False preserves the input URDF values.
# ----------------------------------------------------------------------------
# Target total mass in kg. Measured real MOZI V1.1 ready-to-walk mass is 1.111 kg (raw SolidWorks URDF is 1.064 kg).
TARGET_TOTAL_MASS_KG: float | None = 1.111

# Align the trunk with its lateral plane of symmetry.
# "auto" finds the midpoint of the paired hips along Y. Without a pair the origin stays in place.
# False leaves the trunk origin in place.
# A numeric value supplies the original root offset from the symmetry plane in metres along Y.
CENTER_TRUNK_Y: str | bool | float = "auto"

# Read initial joint damping, friction loss and armature from the BAM calibration.
# Without a BAM file, use URDF dynamics or DEFAULT_JOINT_DYNAMICS.
BAM_JSON: str | None = str(REPO_ROOT / "bam/hd1910M.json")
DEFAULT_JOINT_DYNAMICS = {"damping": 0.005, "frictionloss": 0.01, "armature": 0.0018}

# Simulation timestep in seconds.
TIMESTEP = 0.005

# Handle equal lower and upper revolute or prismatic limits in SolidWorks exports.
# "warn_unlimited" emits a warning and leaves the joint unrestricted.
# "error" stops the conversion.
ZERO_LIMIT_POLICY = "warn_unlimited"

# Optionally replace high-resolution foot collision meshes with fitted boxes while keeping visual meshes.
# False keeps the mesh foot contacts. True selects a flat foot box.
SIMPLIFY_FOOT_COLLISION = False

# IMU site orientation in wxyz order and the HOME pose for zero and HOME self-collision checks.
IMU_QUAT = (0.5, -0.5, -0.5, 0.5)
MOZI_HOME_DEG = {
    "head": 0.0,
    "right_shoulder_pitch": 0.0, "right_shoulder_roll": -5.0, "right_elbow": 0.0,
    "left_shoulder_pitch": 0.0, "left_shoulder_roll": 5.0, "left_elbow": 0.0,
    "right_hip_yaw": 0.0, "right_hip_roll": 0.0, "right_hip_pitch": -2.5,
    "right_knee": 5.0, "right_ankle_pitch": -2.5, "right_ankle_roll": 0.0,
    "left_hip_yaw": 0.0, "left_hip_roll": 0.0, "left_hip_pitch": -2.5,
    "left_knee": 5.0, "left_ankle_pitch": -2.5, "left_ankle_roll": 0.0,
}

# Optional manual overrides
# Examples include {"my_base": "trunk"} and {"my_r_foot": "right", "my_l_foot": "left"}.
BODY_NAME_OVERRIDES: dict[str, str] = {}
JOINT_NAME_OVERRIDES: dict[str, str] = {}
FOOT_LINK_OVERRIDES: dict[str, str] = {}

# ============================================================================
# Generic conversion logic
# ============================================================================

# Joint name aliases for older CAD URDF exports.
MOZI_LEGACY_JOINT_MAP = {
    "head1": "head",
    "r-arm-ji": "right_shoulder_pitch",
    "r-arm-j1": "right_shoulder_pitch",
    "r-arm-j2": "right_shoulder_roll",
    "r-arm-j3": "right_elbow",
    "l-arm-j1": "left_shoulder_pitch",
    "l-arm-j2": "left_shoulder_roll",
    "l-arm-j3": "left_elbow",
    "r-leg-j1": "right_hip_yaw",
    "r-leg-j2": "right_hip_roll",
    "r-leg-j3": "right_hip_pitch",
    "r-leg-j4": "right_knee",
    "r-leg-j5": "right_ankle_pitch",
    "r-leg-j6": "right_ankle_roll",
    "l-leg-j1": "left_hip_yaw",
    "l-leg-j2": "left_hip_roll",
    "l-leg-j3": "left_hip_pitch",
    "l-leg-j4": "left_knee",
    "l-leg-j5": "left_ankle_pitch",
    "l-leg-j6": "left_ankle_roll",
    # In older exports the r-leg-1..6 chain begins with hip pitch, roll and yaw.
    "r-arm-1": "right_shoulder_pitch",
    "r-arm-2": "right_shoulder_roll",
    "r-arm-3": "right_elbow",
    "l-arm-1": "left_shoulder_pitch",
    "l-arm-2": "left_shoulder_roll",
    "l-arm-3": "left_elbow",
    "r-leg-1": "right_hip_pitch",
    "r-leg-2": "right_hip_roll",
    "r-leg-3": "right_hip_yaw",
    "r-leg-4": "right_knee",
    "r-leg-5": "right_ankle_pitch",
    "r-leg-6": "right_ankle_roll",
    "l-leg-1": "left_hip_pitch",
    "l-leg-2": "left_hip_roll",
    "l-leg-3": "left_hip_yaw",
    "l-leg-4": "left_knee",
    "l-leg-5": "left_ankle_pitch",
    "l-leg-6": "left_ankle_roll",
}

MOZI_BRANCH_PRIORITY = (
    "head",
    "right_shoulder_pitch",
    "right_hip_pitch",
    "right_hip_yaw",
    "left_shoulder_pitch",
    "left_hip_pitch",
    "left_hip_yaw",
)

MOZI_SYMMETRIC_HIP_PAIRS = (
    ("right_hip_pitch", "left_hip_pitch"),
    ("right_hip_yaw", "left_hip_yaw"),
    ("right_hip_roll", "left_hip_roll"),
)


def _vec(text: str | None, default: tuple[float, ...] = (0.0, 0.0, 0.0)) -> np.ndarray:
    if text is None or not text.strip():
        return np.array(default, dtype=float)
    return np.array([float(x) for x in text.split()], dtype=float)


def _origin(element: ET.Element | None) -> tuple[np.ndarray, np.ndarray]:
    if element is None:
        return np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0])
    origin = element.find("origin")
    if origin is None:
        return np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0])
    pos = _vec(origin.get("xyz"), (0.0, 0.0, 0.0))
    rpy = _vec(origin.get("rpy"), (0.0, 0.0, 0.0))
    quat = np.empty(4, dtype=float)
    mujoco.mju_euler2Quat(quat, rpy, "xyz")
    return pos, quat


def _quat_to_mat(quat: np.ndarray) -> np.ndarray:
    mat = np.empty(9, dtype=float)
    mujoco.mju_quat2Mat(mat, quat)
    return mat.reshape(3, 3)


def _fix_common_typo(name: str) -> str:
    if name.startswith("rright_"):
        return "right_" + name[len("rright_"):]
    if name.startswith("lleft_"):
        return "left_" + name[len("lleft_"):]
    return name


def _map_joint_name(raw: str, preset: str, overrides: dict[str, str]) -> str:
    if raw in overrides:
        return overrides[raw]
    if preset == "mozi":
        cleaned = _fix_common_typo(raw)
        return MOZI_LEGACY_JOINT_MAP.get(cleaned, cleaned)
    return raw


def _detect_foot_links(
    links: dict[str, ET.Element],
    children: dict[str, list[ET.Element]],
    preset: str,
    overrides: dict[str, str],
) -> dict[str, str]:
    """Identify right/left foot links -> {'link_name': 'right'|'left'}."""
    feet = dict(overrides)
    if preset != "mozi":
        return feet

    leaf_links = {name for name in links if not children.get(name)}
    explicit_candidates = {
        "r-leg-6": "right",
        "l-leg-6": "left",
        "right_ankle_roll": "right",
        "left_ankle_roll": "left",
        "right_foot": "right",
        "left_foot": "left",
        "foot": "right",
        "foot_2": "left",
    }
    for lname, side in explicit_candidates.items():
        if lname in links and lname not in feet and side not in feet.values():
            feet[lname] = side

    # Fallback heuristic on remaining leaf links
    for lname in sorted(leaf_links):
        if lname in feet:
            continue
        low = _fix_common_typo(lname).lower()
        if any(tok in low for tok in ("foot", "sole", "ankle_roll")):
            if ("right" in low or low.startswith("r_") or low.startswith("r-")) and "right" not in feet.values():
                feet[lname] = "right"
            elif ("left" in low or low.startswith("l_") or low.startswith("l-")) and "left" not in feet.values():
                feet[lname] = "left"
    return feet


def _map_body_name(
    raw: str,
    *,
    is_root: bool,
    foot_links: dict[str, str],
    preset: str,
    overrides: dict[str, str],
) -> str:
    if raw in overrides:
        return overrides[raw]
    if preset == "mozi":
        if is_root:
            return "trunk"
        if raw in foot_links:
            return "foot" if foot_links[raw] == "right" else "foot_2"
        return _fix_common_typo(raw)
    return raw


def _resolve_mesh_path(filename: str, urdf_path: Path, mesh_dir: Path | None = None) -> Path:
    """Resolve package://, relative, absolute, or custom-dir URDF mesh paths."""
    urdf_dir = urdf_path.parent
    pkg_dir = urdf_dir.parent
    basename = Path(filename).name
    candidates: list[Path] = []

    if mesh_dir is not None:
        candidates.extend([mesh_dir / basename, mesh_dir / filename])

    if filename.startswith("file://"):
        p = Path(filename[len("file://"):])
        if p.is_file():
            return p.resolve()

    if filename.startswith("package://"):
        rel_after_pkg = filename[len("package://"):]
        parts = rel_after_pkg.split("/", 1)
        subpath = parts[1] if len(parts) > 1 else parts[0]
        candidates.extend([
            pkg_dir / subpath,
            urdf_dir / subpath,
            pkg_dir / "meshes" / basename,
            urdf_dir / "meshes" / basename,
            pkg_dir.parent / rel_after_pkg,
        ])
    else:
        raw_p = Path(filename)
        if raw_p.is_absolute():
            candidates.extend([raw_p, pkg_dir / "meshes" / basename])
        else:
            candidates.extend([
                urdf_dir / raw_p,
                pkg_dir / raw_p,
                pkg_dir / "meshes" / basename,
                urdf_dir / "meshes" / basename,
            ])

    for c in candidates:
        if c.is_file():
            return c.resolve()

    # Case-insensitive & subdirectory fallback under mesh_dir or pkg_dir/meshes
    search_roots = [r for r in (mesh_dir, pkg_dir / "meshes") if r is not None and r.is_dir()]
    target_low = basename.lower()
    urdf_tokens = set(re.findall(r"[a-z0-9]+", urdf_path.stem.lower()))
    matches: list[tuple[int, Path]] = []
    for root_dir in search_roots:
        for f in root_dir.rglob("*"):
            if f.is_file() and f.name.lower() == target_low:
                dir_tokens = set(re.findall(r"[a-z0-9]+", f.parent.name.lower()))
                score = len(urdf_tokens & dir_tokens)
                # Boost directories whose name is part of the URDF stem
                if f.parent.name.lower() in urdf_path.stem.lower():
                    score += 5
                matches.append((score, f.resolve()))
    if matches:
        matches.sort(key=lambda x: (-x[0], len(str(x[1]))))
        return matches[0][1]

    tried = ", ".join(str(c) for c in candidates)
    raise FileNotFoundError(
        f"Mesh not found for URDF filename={filename!r}. Tried: {tried}. "
        f"Hint: pass --mesh-dir /path/to/meshes or set MESH_DIR at top of urdf2xml.py."
    )


def _read_mesh_vertices(path: Path, scale: np.ndarray | None = None) -> np.ndarray:
    """Read vertices from binary STL, ASCII STL, or OBJ mesh files."""
    ext = path.suffix.lower()
    if ext == ".stl":
        raw = path.read_bytes()
        if len(raw) >= 84:
            n_tris = struct.unpack("<I", raw[80:84])[0]
            if len(raw) == 84 + n_tris * 50:
                dtype = np.dtype([("n", "<3f4"), ("v", "<9f4"), ("attr", "<u2")])
                verts = np.frombuffer(raw[84:], dtype=dtype)["v"].reshape(-1, 3).astype(float)
            else:
                pts = []
                for line in raw.decode("utf-8", errors="ignore").splitlines():
                    toks = line.strip().split()
                    if len(toks) == 4 and toks[0].lower() == "vertex":
                        pts.append((float(toks[1]), float(toks[2]), float(toks[3])))
                if not pts:
                    raise ValueError(f"Could not parse ASCII/binary STL vertices: {path}")
                verts = np.asarray(pts, dtype=float)
        else:
            raise ValueError(f"STL file too short: {path}")
    elif ext == ".obj":
        pts = []
        for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            toks = line.strip().split()
            if len(toks) >= 4 and toks[0] == "v":
                pts.append((float(toks[1]), float(toks[2]), float(toks[3])))
        if not pts:
            raise ValueError(f"No vertices found in OBJ: {path}")
        verts = np.asarray(pts, dtype=float)
    else:
        raise ValueError(f"Unsupported mesh format for vertex bounds: {path}")

    if scale is not None:
        verts = verts * scale[None, :]
    return verts


def _find_root_link(
    links: dict[str, ET.Element],
    joints: list[ET.Element],
) -> tuple[str, list[str]]:
    """Find the topological root link, skipping a dummy massless 'world' root if present."""
    warnings: list[str] = []
    child_links = {j.find("child").get("link") for j in joints}
    roots = [name for name in links if name not in child_links]
    if not roots:
        raise ValueError("URDF kinematic graph has a cycle: no root link found.")
    if len(roots) > 1:
        # Prefer non-'world' root with children
        children_count = {r: sum(1 for j in joints if j.find("parent").get("link") == r) for r in roots}
        roots.sort(key=lambda r: (r == "world", -children_count[r]))
        warnings.append(f"Multiple disconnected roots found ({roots}); selected {roots[0]!r}.")

    root = roots[0]
    # Skip ROS-style dummy <link name="world"/> connected via a single fixed joint
    if root.lower() == "world" and links[root].find("inertial") is None:
        out_joints = [j for j in joints if j.find("parent").get("link") == root]
        if len(out_joints) == 1 and out_joints[0].get("type") == "fixed":
            actual_root = out_joints[0].find("child").get("link")
            warnings.append(f"Skipped dummy 'world' link; using {actual_root!r} as robot root.")
            return actual_root, warnings
    return root, warnings


def _load_joint_dynamics(bam_json: str | Path | None, defaults: dict[str, float]) -> tuple[dict[str, float], str]:
    if bam_json:
        p = Path(bam_json)
        if p.is_file():
            data = json.loads(p.read_text(encoding="utf-8"))
            dyn = {
                "damping": float(data.get("friction_viscous", defaults["damping"])),
                "frictionloss": float(data.get("friction_base", defaults["frictionloss"])),
                "armature": float(data.get("armature", defaults["armature"])),
            }
            try:
                p_label = p.resolve().relative_to(REPO_ROOT).as_posix()
            except ValueError:
                p_label = p.name
            return dyn, f"BAM JSON ({p_label})"
    return dict(defaults), "DEFAULT_JOINT_DYNAMICS"


def _add_urdf_geom(
    body: Any,
    elem: ET.Element,
    *,
    is_collision: bool,
    geom_name: str,
    urdf_path: Path,
    mesh_dir: Path | None,
    mesh_registry: dict[tuple[Path, tuple[float, float, float]], str],
    spec: Any,
    preset: str,
    materials: dict[str, list[float]],
) -> tuple[Any, dict[str, Any]]:
    """Add one URDF <visual> or <collision> geometry to a MuJoCo MjSpec body."""
    geom_tag = elem.find("geometry")
    if geom_tag is None:
        return None, {}

    pos, quat = _origin(elem)
    group = 3 if is_collision else 2
    meta: dict[str, Any] = {"pos": pos, "quat": quat}

    mesh_el = geom_tag.find("mesh")
    box_el = geom_tag.find("box")
    cyl_el = geom_tag.find("cylinder")
    sph_el = geom_tag.find("sphere")

    rgba = [0.7, 0.7, 0.75, 1.0]
    if not is_collision and preset != "mozi":
        mat = elem.find("material")
        if mat is not None:
            color = mat.find("color")
            if color is not None and color.get("rgba"):
                rgba = _vec(color.get("rgba"), (0.7, 0.7, 0.75, 1.0)).tolist()
            elif mat.get("name") in materials:
                rgba = materials[mat.get("name")]

    if mesh_el is not None:
        mesh_file = _resolve_mesh_path(mesh_el.get("filename"), urdf_path, mesh_dir)
        scale_arr = _vec(mesh_el.get("scale"), (1.0, 1.0, 1.0))
        scale_key = tuple(round(float(x), 8) for x in scale_arr)
        reg_key = (mesh_file, scale_key)
        if reg_key not in mesh_registry:
            base_name = mesh_file.stem
            mesh_name = base_name
            idx = 2
            existing = set(mesh_registry.values())
            while mesh_name in existing:
                mesh_name = f"{base_name}_{idx}"
                idx += 1
            mesh_registry[reg_key] = mesh_name
            # File will be bound once common meshdir is known; store absolute path for now
            m_asset = spec.add_mesh(name=mesh_name, file=str(mesh_file))
            if not np.allclose(scale_arr, [1.0, 1.0, 1.0]):
                m_asset.scale = scale_arr.tolist()
        mesh_name = mesh_registry[reg_key]
        kwargs = dict(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mesh_name, group=group)
        if not is_collision:
            kwargs.update(contype=0, conaffinity=0, rgba=rgba)
        g = body.add_geom(**kwargs)
        g.pos = pos
        g.quat = quat
        if is_collision:
            g.name = geom_name
        meta.update(kind="mesh", mesh_file=mesh_file, scale=scale_arr)
        return g, meta

    if box_el is not None:
        size = _vec(box_el.get("size"), (0.01, 0.01, 0.01)) / 2.0
        kwargs = dict(type=mujoco.mjtGeom.mjGEOM_BOX, size=size.tolist(), group=group)
        if not is_collision:
            kwargs.update(contype=0, conaffinity=0, rgba=rgba)
        g = body.add_geom(**kwargs)
        g.pos = pos
        g.quat = quat
        if is_collision:
            g.name = geom_name
        meta.update(kind="box", half_size=size)
        return g, meta

    if cyl_el is not None:
        r = float(cyl_el.get("radius"))
        half_len = float(cyl_el.get("length")) / 2.0
        kwargs = dict(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[r, half_len, 0.0], group=group)
        if not is_collision:
            kwargs.update(contype=0, conaffinity=0, rgba=rgba)
        g = body.add_geom(**kwargs)
        g.pos = pos
        g.quat = quat
        if is_collision:
            g.name = geom_name
        meta.update(kind="cylinder", radius=r, half_len=half_len)
        return g, meta

    if sph_el is not None:
        r = float(sph_el.get("radius"))
        kwargs = dict(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[r, 0.0, 0.0], group=group)
        if not is_collision:
            kwargs.update(contype=0, conaffinity=0, rgba=rgba)
        g = body.add_geom(**kwargs)
        g.pos = pos
        g.quat = quat
        if is_collision:
            g.name = geom_name
        meta.update(kind="sphere", radius=r)
        return g, meta

    raise ValueError(f"Unsupported URDF <geometry> tag in {geom_name}: {[c.tag for c in geom_tag]}")


def _geom_local_bbox(meta: dict[str, Any]) -> tuple[np.ndarray, np.ndarray] | None:
    """Compute local-frame (body frame) AABB [min, max] for a geom."""
    kind = meta.get("kind")
    pos = meta["pos"]
    rot = _quat_to_mat(meta["quat"])
    if kind == "mesh":
        verts = _read_mesh_vertices(meta["mesh_file"], meta.get("scale"))
        pts = verts @ rot.T + pos
        return pts.min(axis=0), pts.max(axis=0)
    if kind == "box":
        h = meta["half_size"]
        corners = np.array([[sx * h[0], sy * h[1], sz * h[2]]
                            for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
        pts = corners @ rot.T + pos
        return pts.min(axis=0), pts.max(axis=0)
    if kind == "cylinder":
        r, hl = meta["radius"], meta["half_len"]
        corners = np.array([[sx * r, sy * r, sz * hl]
                            for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
        pts = corners @ rot.T + pos
        return pts.min(axis=0), pts.max(axis=0)
    if kind == "sphere":
        r = meta["radius"]
        return pos - r, pos + r
    return None


def _write_scene_xml(scene_path: Path, robot_xml_name: str, model_name: str) -> None:
    scene_path.write_text(
        f"""<mujoco model="{model_name}_scene">
  <include file="{robot_xml_name}"/>

  <visual>
    <headlight diffuse="0.6 0.6 0.6" ambient="0.3 0.3 0.3" specular="0 0 0"/>
    <rgba haze="0.15 0.25 0.35 1"/>
    <global azimuth="160" elevation="-20"/>
  </visual>

  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.3 0.5 0.7" rgb2="0 0 0" width="512" height="3072"/>
    <texture type="2d" name="groundplane" builtin="checker" mark="edge"
             rgb1="0.2 0.3 0.4" rgb2="0.1 0.2 0.3" markrgb="0.8 0.8 0.8" width="300" height="300"/>
    <material name="groundplane" texture="groundplane" texuniform="true" texrepeat="5 5" reflectance="0.2"/>
  </asset>

  <worldbody>
    <light pos="0 0 3.5" dir="0 0 -1" directional="true"/>
    <geom name="floor" size="0 0 0.05" pos="0 0 0" type="plane" material="groundplane"/>
  </worldbody>
</mujoco>
""",
        encoding="utf-8",
    )


def convert_urdf_to_mjcf(
    *,
    urdf_path: str | Path,
    out_dir: str | Path,
    mesh_dir: str | Path | None = MESH_DIR,
    out_name: str | None = None,
    preset: str = PRESET,
    floating_base: bool = FLOATING_BASE,
    mesh_path_mode: str = MESH_PATH_MODE,
    generate_scene: bool = GENERATE_SCENE,
    target_total_mass_kg: float | None = TARGET_TOTAL_MASS_KG,
    center_trunk_y: str | bool | float = CENTER_TRUNK_Y,
    bam_json: str | Path | None = BAM_JSON,
    default_joint_dynamics: dict[str, float] = DEFAULT_JOINT_DYNAMICS,
    timestep: float = TIMESTEP,
    zero_limit_policy: str = ZERO_LIMIT_POLICY,
    simplify_foot_collision: bool = SIMPLIFY_FOOT_COLLISION,
    imu_quat: tuple[float, float, float, float] = IMU_QUAT,
    home_deg: dict[str, float] | None = None,
    body_name_overrides: dict[str, str] | None = None,
    joint_name_overrides: dict[str, str] | None = None,
    foot_link_overrides: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Convert a URDF file to a verified MuJoCo MJCF XML and return an audit report."""
    urdf_file = Path(urdf_path).expanduser().resolve()
    if not urdf_file.is_file():
        raise FileNotFoundError(f"URDF file not found: {urdf_file}")
    custom_mesh_dir = Path(mesh_dir).expanduser().resolve() if mesh_dir else None

    out_folder = Path(out_dir).expanduser().resolve()
    out_folder.mkdir(parents=True, exist_ok=True)
    stem_clean = re.sub(r"\.SLDASM$", "", urdf_file.stem, flags=re.IGNORECASE)
    xml_filename = out_name or f"robot_{stem_clean}.xml"
    if not xml_filename.endswith(".xml"):
        xml_filename += ".xml"
    out_xml = out_folder / xml_filename

    body_ov = dict(body_name_overrides or {})
    joint_ov = dict(joint_name_overrides or {})
    foot_ov = dict(foot_link_overrides or {})
    home_map_deg = MOZI_HOME_DEG if (home_deg is None and preset == "mozi") else (home_deg or {})
    home_rad = {k: math.radians(v) for k, v in home_map_deg.items()}

    tree = ET.parse(urdf_file)
    root_el = tree.getroot()
    if root_el.tag != "robot":
        raise ValueError(f"Expected <robot> root tag in {urdf_file}, got <{root_el.tag}>")

    # Top-level named materials
    materials: dict[str, list[float]] = {}
    for mat in root_el.findall("material"):
        mname = mat.get("name")
        col = mat.find("color")
        if mname and col is not None and col.get("rgba"):
            materials[mname] = _vec(col.get("rgba"), (0.7, 0.7, 0.75, 1.0)).tolist()

    links = {l.get("name"): l for l in root_el.findall("link")}
    all_joints = root_el.findall("joint")
    root_link_name, warnings = _find_root_link(links, all_joints)

    children: dict[str, list[ET.Element]] = {}
    for j in all_joints:
        children.setdefault(j.find("parent").get("link"), []).append(j)

    # Calculate raw URDF mass over reachable links
    reachable_links: list[str] = []

    def _collect_reachable(lname: str) -> None:
        reachable_links.append(lname)
        for j in children.get(lname, ()):
            _collect_reachable(j.find("child").get("link"))

    _collect_reachable(root_link_name)

    urdf_mass = 0.0
    for lname in reachable_links:
        ine = links[lname].find("inertial")
        if ine is not None and ine.find("mass") is not None:
            urdf_mass += float(ine.find("mass").get("value"))

    if target_total_mass_kg is not None:
        if urdf_mass <= 0:
            raise ValueError("Cannot scale mass: URDF total mass is 0.")
        k_mass = float(target_total_mass_kg) / urdf_mass
    else:
        k_mass = 1.0

    jdyn_base, jdyn_source = _load_joint_dynamics(bam_json, default_joint_dynamics)
    foot_links = _detect_foot_links(links, children, preset, foot_ov)

    spec = mujoco.MjSpec()
    spec.modelname = Path(xml_filename).stem.removeprefix("robot_") or stem_clean
    spec.compiler.degree = False
    spec.compiler.inertiafromgeom = mujoco.mjtInertiaFromGeom.mjINERTIAFROMGEOM_FALSE
    spec.option.timestep = float(timestep)

    mesh_registry: dict[tuple[Path, tuple[float, float, float]], str] = {}
    joint_warnings: list[str] = []
    zero_limit_joints: list[str] = []
    zero_effort_joints: list[str] = []
    joint_name_seen: set[str] = set()

    def _fill_body(body: Any, link_el: ET.Element, *, is_root: bool) -> None:
        lname = link_el.get("name")
        bname = body.name
        ine = link_el.find("inertial")
        if ine is not None and ine.find("mass") is not None and float(ine.find("mass").get("value")) > 1e-12:
            mass = float(ine.find("mass").get("value")) * k_mass
            ipos, iquat = _origin(ine)
            it = ine.find("inertia")
            I_local = np.array(
                [
                    [float(it.get("ixx")), float(it.get("ixy")), float(it.get("ixz"))],
                    [float(it.get("ixy")), float(it.get("iyy")), float(it.get("iyz"))],
                    [float(it.get("ixz")), float(it.get("iyz")), float(it.get("izz"))],
                ],
                dtype=float,
            ) * k_mass
            # Rotate inertia tensor into body frame if inertial <origin rpy> is non-zero
            R = _quat_to_mat(iquat)
            I_body = R @ I_local @ R.T
            I_body = 0.5 * (I_body + I_body.T)
            eigvals = np.linalg.eigvalsh(I_body)
            if eigvals[0] <= 0 or (eigvals[0] + eigvals[1] < eigvals[2] - 1e-10):
                warnings.append(
                    f"Link {lname!r} has non-physical inertia eigenvalues {eigvals.tolist()}; clamped to positive floor."
                )
                eigvals_fixed = np.maximum(eigvals, 1e-9)
                # Ensure triangle inequality
                if eigvals_fixed[0] + eigvals_fixed[1] < eigvals_fixed[2]:
                    eigvals_fixed[2] = eigvals_fixed[0] + eigvals_fixed[1] - 1e-10
                _, eigvecs = np.linalg.eigh(I_body)
                I_body = eigvecs @ np.diag(eigvals_fixed) @ eigvecs.T

            body.explicitinertial = True
            body.mass = mass
            body.ipos = ipos
            body.fullinertia = [
                float(I_body[0, 0]), float(I_body[1, 1]), float(I_body[2, 2]),
                float(I_body[0, 1]), float(I_body[0, 2]), float(I_body[1, 2]),
            ]
        else:
            # Dummy/sensor frame link without mass
            body.explicitinertial = True
            body.mass = 1e-6
            body.ipos = np.zeros(3)
            body.inertia = [1e-9, 1e-9, 1e-9]
            if not is_root:
                warnings.append(f"Link {lname!r} had missing/zero mass; assigned tiny dummy inertia (1e-6 kg).")

        # Visuals
        for idx, vis in enumerate(link_el.findall("visual")):
            _add_urdf_geom(
                body, vis, is_collision=False, geom_name=f"{bname}_visual_{idx}",
                urdf_path=urdf_file, mesh_dir=custom_mesh_dir, mesh_registry=mesh_registry,
                spec=spec, preset=preset, materials=materials,
            )

        # Collisions
        col_elems = link_el.findall("collision")
        is_foot = lname in foot_links
        foot_bboxes: list[tuple[np.ndarray, np.ndarray]] = []
        col_geoms_added = []

        for idx, col in enumerate(col_elems):
            if is_foot:
                cname = f"{foot_links[lname]}_foot_collision_{idx + 1}"
            elif len(col_elems) == 1:
                cname = f"{bname}_collision"
            else:
                cname = f"{bname}_collision_{idx + 1}"

            if is_foot and simplify_foot_collision:
                # Compute bbox without adding raw mesh collision geom
                geom_tag = col.find("geometry")
                pos, quat = _origin(col)
                mesh_el = geom_tag.find("mesh") if geom_tag is not None else None
                if mesh_el is not None:
                    mf = _resolve_mesh_path(mesh_el.get("filename"), urdf_file, custom_mesh_dir)
                    sc = _vec(mesh_el.get("scale"), (1.0, 1.0, 1.0))
                    bb = _geom_local_bbox({"kind": "mesh", "pos": pos, "quat": quat, "mesh_file": mf, "scale": sc})
                    if bb is not None:
                        foot_bboxes.append(bb)
                else:
                    g, meta = _add_urdf_geom(
                        body, col, is_collision=True, geom_name=cname,
                        urdf_path=urdf_file, mesh_dir=custom_mesh_dir, mesh_registry=mesh_registry,
                        spec=spec, preset=preset, materials=materials,
                    )
                    if g is not None:
                        col_geoms_added.append(g)
                        bb = _geom_local_bbox(meta)
                        if bb is not None:
                            foot_bboxes.append(bb)
            else:
                g, meta = _add_urdf_geom(
                    body, col, is_collision=True, geom_name=cname,
                    urdf_path=urdf_file, mesh_dir=custom_mesh_dir, mesh_registry=mesh_registry,
                    spec=spec, preset=preset, materials=materials,
                )
                if g is not None:
                    col_geoms_added.append(g)
                    if is_foot:
                        bb = _geom_local_bbox(meta)
                        if bb is not None:
                            foot_bboxes.append(bb)

        if is_foot and foot_bboxes:
            lo = np.min([b[0] for b in foot_bboxes], axis=0)
            hi = np.max([b[1] for b in foot_bboxes], axis=0)
            if simplify_foot_collision:
                center = (lo + hi) / 2.0
                half_size = np.maximum((hi - lo) / 2.0, 1e-4)
                # Use sole-thickness box near bottom if full link includes ankle bracket, or tight AABB
                sole_half_h = min(float(half_size[2]), 0.005)
                box_center = np.array([center[0], center[1], lo[2] + sole_half_h])
                box_half = np.array([half_size[0], half_size[1], sole_half_h])
                g_box = body.add_geom(
                    name=f"{foot_links[lname]}_foot_collision_1",
                    type=mujoco.mjtGeom.mjGEOM_BOX,
                    pos=box_center.tolist(),
                    size=box_half.tolist(),
                    group=3,
                )
                col_geoms_added.append(g_box)

            s = body.add_site(name=f"{foot_links[lname]}_foot")
            s.pos = [float((lo[0] + hi[0]) / 2.0), float((lo[1] + hi[1]) / 2.0), float(lo[2])]
            s.size = [0.003, 0.003, 0.003]
            s.group = 3

    def _branch_sort_key(j_el: ET.Element) -> tuple[int, str]:
        jn = _map_joint_name(j_el.get("name"), preset, joint_ov)
        if preset == "mozi" and jn in MOZI_BRANCH_PRIORITY:
            return (MOZI_BRANCH_PRIORITY.index(jn), jn)
        return (len(MOZI_BRANCH_PRIORITY), jn)

    def _add_children(parent_body: Any, parent_lname: str, shift: np.ndarray) -> None:
        branch = list(children.get(parent_lname, ()))
        if preset == "mozi" and parent_lname == root_link_name:
            branch.sort(key=_branch_sort_key)

        for j in branch:
            raw_jname = j.get("name")
            jtype = j.get("type", "fixed")
            child_lname = j.find("child").get("link")
            child_bname = _map_body_name(
                child_lname, is_root=False, foot_links=foot_links, preset=preset, overrides=body_ov
            )
            b = parent_body.add_body(name=child_bname)
            jpos, jquat = _origin(j)
            b.pos = (jpos - shift).tolist()
            if not np.allclose(jquat, [1.0, 0.0, 0.0, 0.0]):
                b.quat = jquat.tolist()

            jn = _map_joint_name(raw_jname, preset, joint_ov)
            if jtype in ("revolute", "continuous", "prismatic"):
                if jn in joint_name_seen:
                    raise ValueError(f"Duplicate mapped joint name {jn!r} (from {raw_jname!r}).")
                joint_name_seen.add(jn)

                mj_type = (
                    mujoco.mjtJoint.mjJNT_SLIDE if jtype == "prismatic" else mujoco.mjtJoint.mjJNT_HINGE
                )
                jt = b.add_joint(name=jn, type=mj_type)
                axis_el = j.find("axis")
                jt.axis = _vec(axis_el.get("xyz") if axis_el is not None else "1 0 0", (1.0, 0.0, 0.0)).tolist()

                # Joint dynamics: BAM override if provided, else URDF <dynamics>, else defaults
                dyn_el = j.find("dynamics")
                if bam_json and Path(bam_json).is_file():
                    damping = jdyn_base["damping"]
                    frictionloss = jdyn_base["frictionloss"]
                    armature = jdyn_base["armature"]
                else:
                    damping = float(dyn_el.get("damping")) if (dyn_el is not None and dyn_el.get("damping")) else jdyn_base["damping"]
                    frictionloss = float(dyn_el.get("friction")) if (dyn_el is not None and dyn_el.get("friction")) else jdyn_base["frictionloss"]
                    armature = jdyn_base["armature"]
                jt.damping = [damping, 0.0, 0.0]
                jt.frictionloss = frictionloss
                jt.armature = armature

                lim = j.find("limit")
                if jtype == "continuous":
                    jt.limited = mujoco.mjtLimited.mjLIMITED_FALSE
                elif lim is not None:
                    lo = float(lim.get("lower", "0"))
                    hi = float(lim.get("upper", "0"))
                    eff = float(lim.get("effort", "0"))
                    if eff == 0.0:
                        zero_effort_joints.append(jn)
                    if hi > lo:
                        jt.range = [lo, hi]
                        jt.limited = mujoco.mjtLimited.mjLIMITED_TRUE
                    else:
                        zero_limit_joints.append(jn)
                        if zero_limit_policy == "error":
                            raise ValueError(f"Joint {jn!r} has invalid/zero range [{lo}, {hi}].")
                        jt.limited = mujoco.mjtLimited.mjLIMITED_FALSE
                        joint_warnings.append(
                            f"Joint {jn!r} has lower==upper ({lo}); set limited=false (check CAD limits!)."
                        )
                else:
                    jt.limited = mujoco.mjtLimited.mjLIMITED_FALSE
                    joint_warnings.append(f"Joint {jn!r} ({jtype}) missing <limit>; set limited=false.")
            elif jtype == "fixed":
                pass  # Rigid child body with no joint
            elif jtype == "floating":
                b.add_freejoint(name=f"{child_bname}_freejoint")
            else:
                joint_warnings.append(f"Joint {raw_jname!r} has unsupported type {jtype!r}; treated as fixed.")

            _fill_body(b, links[child_lname], is_root=False)
            _add_children(b, child_lname, np.zeros(3))

    # Build root body
    root_bname = _map_body_name(
        root_link_name, is_root=True, foot_links=foot_links, preset=preset, overrides=body_ov
    )
    trunk = spec.worldbody.add_body(name=root_bname)
    if floating_base:
        trunk.add_freejoint(name=f"{root_bname}_freejoint")
    _fill_body(trunk, links[root_link_name], is_root=True)

    # Optional symmetry-plane Y centering on trunk
    shift = np.zeros(3)
    if isinstance(center_trunk_y, (int, float)) and not isinstance(center_trunk_y, bool):
        shift = np.array([0.0, float(center_trunk_y), 0.0])
    elif center_trunk_y == "auto":
        root_children_by_jname = {
            _map_joint_name(j.get("name"), preset, joint_ov): j
            for j in children.get(root_link_name, ())
        }
        for r_name, l_name in MOZI_SYMMETRIC_HIP_PAIRS:
            if r_name in root_children_by_jname and l_name in root_children_by_jname:
                y_r = _origin(root_children_by_jname[r_name])[0][1]
                y_l = _origin(root_children_by_jname[l_name])[0][1]
                y_mid = 0.5 * (y_r + y_l)
                if abs(y_mid) > 1e-6:
                    shift = np.array([0.0, y_mid, 0.0])
                break

    if np.any(shift != 0.0):
        trunk.ipos = (np.asarray(trunk.ipos) - shift).tolist()
        for g in trunk.geoms:
            g.pos = (np.asarray(g.pos) - shift).tolist()

    if preset == "mozi":
        s_body = trunk.add_site(name="body")
        s_body.group = 3
        s_imu = trunk.add_site(name="imu")
        s_imu.pos = (-shift).tolist()
        s_imu.quat = list(imu_quat)
        s_imu.group = 3

    _add_children(trunk, root_link_name, shift)

    # Compute common meshdir and rewrite mesh file entries relative to it
    common_mesh_dir: Path | None = None
    if mesh_registry:
        mesh_parents = [p.parent for p, _ in mesh_registry.keys()]
        common_mesh_dir = Path(os.path.commonpath([str(p) for p in mesh_parents])).resolve()
        spec.meshdir = str(common_mesh_dir)
        mesh_by_name = {m.name: m for m in spec.meshes}
        for (mesh_file, _), mname in mesh_registry.items():
            mesh_by_name[mname].file = os.path.relpath(mesh_file, common_mesh_dir).replace("\\", "/")

    # Add actuators strictly in compiled joint tree order (hinge + slide)
    actuated_types = {mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE}
    for j in spec.joints:
        if j.type in actuated_types:
            act = spec.add_actuator(name=j.name, target=j.name)
            act.trntype = mujoco.mjtTrn.mjTRN_JOINT
            act.gear = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]

    # Add standard MOZI sensors
    if preset == "mozi":
        for stype, sname in (
            ("framequat", "orientation"),
            ("gyro", "angular-velocity"),
            ("gyro", "imu_ang_vel"),
            ("velocimeter", "imu_lin_vel"),
            ("accelerometer", "imu_accel"),
        ):
            se = spec.add_sensor()
            se.name = sname
            se.type = getattr(mujoco.mjtSensor, f"mjSENS_{stype.upper()}")
            se.objtype = mujoco.mjtObj.mjOBJ_SITE
            se.objname = "imu"

        se = spec.add_sensor()
        se.name = "root_angmom"
        se.type = mujoco.mjtSensor.mjSENS_SUBTREEANGMOM
        se.objtype = mujoco.mjtObj.mjOBJ_BODY
        se.objname = root_bname

    # Compile & assert actuator order == joint tree order
    m = spec.compile()
    active_jnt_ids = np.flatnonzero(
        (m.jnt_type == mujoco.mjtJoint.mjJNT_HINGE) | (m.jnt_type == mujoco.mjtJoint.mjJNT_SLIDE)
    )
    if len(active_jnt_ids) > 0:
        assert np.array_equal(m.actuator_trnid[:, 0], active_jnt_ids), (
            f"Actuator joint IDs {m.actuator_trnid[:, 0].tolist()} != joint tree IDs {active_jnt_ids.tolist()}"
        )

    # Auto-detect initial overlapping geom pairs at zero pose (+ HOME pose if applicable)
    d = mujoco.MjData(m)
    poses_to_check: list[dict[str, float]] = [{}]
    model_joint_names = {m.joint(j).name for j in active_jnt_ids}
    if home_rad and any(k in model_joint_names for k in home_rad):
        poses_to_check.append({k: v for k, v in home_rad.items() if k in model_joint_names})

    excluded_pairs: set[tuple[str, str]] = set()
    for pose in poses_to_check:
        mujoco.mj_resetData(m, d)
        if floating_base and m.nq >= 3:
            d.qpos[2] = 1.0
        for jn, qv in pose.items():
            d.qpos[m.jnt_qposadr[m.joint(jn).id]] = qv
        mujoco.mj_forward(m, d)
        for c in d.contact[:d.ncon]:
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            if b1 > 0 and b2 > 0 and b1 != b2:
                excluded_pairs.add(tuple(sorted((m.body(b1).name, m.body(b2).name))))

    for b1, b2 in sorted(excluded_pairs):
        spec.add_exclude(bodyname1=b1, bodyname2=b2)

    xml_text = spec.to_xml()

    # Rewrite meshdir to portable relative path if requested
    final_meshdir_str: str | None = None
    if common_mesh_dir is not None:
        if mesh_path_mode == "relative":
            rel_meshdir = os.path.relpath(common_mesh_dir, out_folder).replace("\\", "/")
            if not rel_meshdir.endswith("/"):
                rel_meshdir += "/"
            final_meshdir_str = rel_meshdir
            xml_text = re.sub(r'meshdir="[^"]*"', f'meshdir="{rel_meshdir}"', xml_text, count=1)
        elif mesh_path_mode == "absolute":
            final_meshdir_str = str(common_mesh_dir) + "/"
        else:
            raise ValueError(f"Unsupported mesh_path_mode={mesh_path_mode!r}; expected 'relative' or 'absolute'.")

    header_parts = [
        f"Built from {urdf_file.name} by urdf2xml.py (preset={preset}, floating_base={floating_base})",
        f"mass={urdf_mass * k_mass * 1000:.2f}g (URDF {urdf_mass * 1000:.2f}g x {k_mass:.5f})",
        f"trunk_y_shift={shift[1] * 1000:+.3f}mm",
        f"joint_dynamics={jdyn_base} ({jdyn_source})",
        f"excluded_pairs={sorted(excluded_pairs)}",
    ]
    if simplify_foot_collision:
        header_parts.append("foot_collision=simplified_box")
    comment = f"<!-- {'; '.join(header_parts)} -->\n"
    out_xml.write_text(comment + xml_text, encoding="utf-8")

    scene_xml: Path | None = None
    if generate_scene:
        scene_name = f"scene_{out_xml.stem.removeprefix('robot_')}.xml"
        scene_xml = out_folder / scene_name
        _write_scene_xml(scene_xml, out_xml.name, spec.modelname)

    # Independent reload verification from disk
    m_check = mujoco.MjModel.from_xml_path(str(out_xml))
    d_check = mujoco.MjData(m_check)
    check_active_ids = np.flatnonzero(
        (m_check.jnt_type == mujoco.mjtJoint.mjJNT_HINGE) | (m_check.jnt_type == mujoco.mjtJoint.mjJNT_SLIDE)
    )
    act_names = [m_check.actuator(a).name for a in range(m_check.nu)]
    jnt_names = [m_check.joint(j).name for j in check_active_ids]
    assert act_names == jnt_names, f"Reloaded actuator/joint mismatch: {act_names} vs {jnt_names}"

    # Verify zero self-contacts at zero & HOME pose and measure standing height if foot sites exist
    standing_h_zero: float | None = None
    standing_h_home: float | None = None
    ncon_after: dict[str, int] = {}
    site_names = {m_check.site(i).name for i in range(m_check.nsite)}
    foot_site_names = [s for s in ("right_foot", "left_foot") if s in site_names]

    for label, pose in [("zero", {}), ("home", {k: v for k, v in home_rad.items() if k in model_joint_names})]:
        if label == "home" and not pose:
            continue
        mujoco.mj_resetData(m_check, d_check)
        for jn, qv in pose.items():
            d_check.qpos[m_check.jnt_qposadr[m_check.joint(jn).id]] = qv
        mujoco.mj_forward(m_check, d_check)
        if foot_site_names:
            min_z = min(float(d_check.site_xpos[m_check.site(s).id, 2]) for s in foot_site_names)
            h = -min_z + 0.001
            if label == "zero":
                standing_h_zero = h
            else:
                standing_h_home = h
        if floating_base and m_check.nq >= 3:
            d_check.qpos[2] = 1.0
            mujoco.mj_forward(m_check, d_check)
        ncon_after[label] = int(d_check.ncon)

    if scene_xml is not None:
        mujoco.MjModel.from_xml_path(str(scene_xml))

    return {
        "urdf": str(urdf_file),
        "out_xml": str(out_xml),
        "scene_xml": str(scene_xml) if scene_xml else None,
        "meshdir": final_meshdir_str,
        "preset": preset,
        "floating_base": floating_base,
        "nbody": int(m_check.nbody),
        "n_active_joints": len(jnt_names),
        "joint_names": jnt_names,
        "n_actuators": int(m_check.nu),
        "n_sensors": int(m_check.nsensor),
        "urdf_mass_g": urdf_mass * 1000.0,
        "final_mass_g": float(m_check.body_mass.sum() * 1000.0),
        "mass_scale": k_mass,
        "trunk_y_shift_mm": float(shift[1] * 1000.0),
        "foot_links": foot_links,
        "standing_height_zero_m": standing_h_zero,
        "standing_height_home_m": standing_h_home,
        "self_contacts_after_exclude": ncon_after,
        "excluded_pairs": sorted(excluded_pairs),
        "zero_limit_joints": zero_limit_joints,
        "zero_effort_joints": zero_effort_joints,
        "warnings": warnings + joint_warnings,
    }


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Convert URDF to verified MuJoCo MJCF XML.")
    p.add_argument("--urdf", default=None, help="Input URDF file path (default: top-level URDF_PATH).")
    p.add_argument("--mesh-dir", default=MESH_DIR, help="Optional explicit directory containing meshes.")
    p.add_argument("--out-dir", default=OUT_DIR, help="Output directory for generated XML.")
    p.add_argument("--out-name", default=None, help="Output XML filename (default: OUT_NAME or auto from URDF).")
    p.add_argument("--preset", choices=("mozi", "generic"), default=PRESET, help="Naming/sensor preset.")
    base_group = p.add_mutually_exclusive_group()
    base_group.add_argument("--floating-base", dest="floating_base", action="store_true", default=FLOATING_BASE)
    base_group.add_argument("--fixed-base", dest="floating_base", action="store_false")
    p.add_argument("--mesh-path-mode", choices=("relative", "absolute"), default=MESH_PATH_MODE)
    p.add_argument("--mass", type=float, default=TARGET_TOTAL_MASS_KG, help="Scale total mass to target kg (0 = disable).")
    p.add_argument("--no-mass-scale", action="store_true", help="Preserve raw URDF mass without scaling.")
    p.add_argument("--center-trunk-y", default=str(CENTER_TRUNK_Y), help="'auto', 'false', or numeric offset in meters.")
    p.add_argument("--bam-json", default=BAM_JSON, help="Optional BAM JSON path for joint dynamics.")
    p.add_argument("--no-bam-json", action="store_true", help="Ignore BAM_JSON and use URDF/default joint dynamics.")
    p.add_argument("--simplify-foot-collision", action="store_true", default=SIMPLIFY_FOOT_COLLISION)
    p.add_argument("--no-scene", action="store_true", default=not GENERATE_SCENE)
    p.add_argument("--zero-limit-policy", choices=("warn_unlimited", "error"), default=ZERO_LIMIT_POLICY)
    return p.parse_args()


def _parse_center_trunk_y(raw: str) -> str | bool | float:
    low = raw.strip().lower()
    if low == "auto":
        return "auto"
    if low in ("false", "no", "none", "0"):
        return False
    return float(raw)


def main() -> None:
    args = _parse_args()
    urdf_path = args.urdf if args.urdf is not None else URDF_PATH
    # If user overrides --urdf via CLI without specifying --out-name, auto-derive output name from that URDF
    if args.out_name is not None:
        out_name = args.out_name
    elif args.urdf is not None and Path(args.urdf).resolve() != Path(URDF_PATH).resolve():
        out_name = None
    else:
        out_name = OUT_NAME
    target_mass = None if (args.no_mass_scale or args.mass is None or args.mass <= 0) else float(args.mass)
    bam_path = None if args.no_bam_json else args.bam_json

    report = convert_urdf_to_mjcf(
        urdf_path=urdf_path,
        out_dir=args.out_dir,
        mesh_dir=args.mesh_dir,
        out_name=out_name,
        preset=args.preset,
        floating_base=args.floating_base,
        mesh_path_mode=args.mesh_path_mode,
        generate_scene=not args.no_scene,
        target_total_mass_kg=target_mass,
        center_trunk_y=_parse_center_trunk_y(args.center_trunk_y),
        bam_json=bam_path,
        simplify_foot_collision=args.simplify_foot_collision,
        zero_limit_policy=args.zero_limit_policy,
    )

    print("=" * 72)
    print(f"[OK] URDF -> MJCF 转换并编译校验通过")
    print(f"  输入 URDF   : {report['urdf']}")
    print(f"  输出 XML    : {report['out_xml']}")
    if report["scene_xml"]:
        print(f"  预览场景    : {report['scene_xml']}")
    print(f"  Mesh 目录   : {report['meshdir']} (mode={args.mesh_path_mode})")
    print(f"  模式 / 基座 : preset={report['preset']}, floating_base={report['floating_base']}")
    print(
        f"  结构统计    : bodies={report['nbody']}, active_joints={report['n_active_joints']}, "
        f"actuators={report['n_actuators']}, sensors={report['n_sensors']}"
    )
    print(
        f"  整机质量    : {report['final_mass_g']:.2f} g "
        f"(URDF 原始 {report['urdf_mass_g']:.2f} g x {report['mass_scale']:.5f})"
    )
    print(f"  躯干 Y 平移 : {report['trunk_y_shift_mm']:+.3f} mm")
    if report["foot_links"]:
        print(f"  识别足端    : {report['foot_links']}")
    if report["standing_height_zero_m"] is not None:
        h_str = f"zero={report['standing_height_zero_m']:.5f} m"
        if report["standing_height_home_m"] is not None:
            h_str += f", HOME={report['standing_height_home_m']:.5f} m"
        print(f"  站立高度    : {h_str} (脚底离地 1 mm)")
    print(f"  排除碰撞对  : {report['excluded_pairs']}")
    print(f"  重加载自碰  : {report['self_contacts_after_exclude']}")
    print(f"  关节/执行器树顺序 ({report['n_active_joints']}): {report['joint_names']}")
    if report["zero_effort_joints"]:
        print(f"  [提示] {len(report['zero_effort_joints'])} 个关节在 URDF 中 effort=0（训练时由 BAM/执行器配置决定力矩上限）")
    for w in report["warnings"]:
        print(f"  [WARN] {w}")
    if report["scene_xml"]:
        print(f"\n预览命令: python -m mujoco.viewer --mjcf={report['scene_xml']}")
    print("=" * 72)


if __name__ == "__main__":
    main()
