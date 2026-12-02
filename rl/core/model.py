"""Model-derived, versioned observation/action contract for the current CAD assets."""
from pathlib import Path
from functools import lru_cache
import json
import xml.etree.ElementTree as ET
import numpy as np
import mujoco
from .urdf_builder import MOZI_V1_JOINT_MAP, MOZI_V1_URDF

ROOT = Path(__file__).resolve().parents[2]
URDF = MOZI_V1_URDF
XML = ROOT / 'model/mjcf/robot_moziv1.0.xml'
MODEL_ID = 'mozi-v1-20261118'
CAD_LIMIT_SOURCE = 'mozi_v1_urdf'
JOINTS = tuple(f'{side}_{name}' for side in ('right', 'left') for name in (
    'shoulder_pitch', 'shoulder_roll', 'elbow', 'hip_yaw', 'hip_roll',
    'hip_pitch', 'knee', 'ankle_pitch', 'ankle_roll'))
# Axial-vector reflection in sagittal plane: pitch unchanged, roll/yaw negated.
SIGNS = np.array([1, -1, 1, -1, -1, 1, 1, 1, -1] * 2)
PERM = np.r_[np.arange(9, 18), np.arange(9)]
HOME = dict.fromkeys(('head',) + JOINTS, 0.)
SCALE = dict(zip(JOINTS, [.25, .15, .20, .18, .20, .45, .55, .35, .20] * 2))
# Conservative task envelope INSIDE the CAD limits, not fictitious servo limits.
ENVELOPE = {'shoulder_pitch': (-.7,.7), 'elbow': (-1.1,.15), 'hip_yaw': (-.45,.45),
            'hip_roll': (-.4,.4), 'hip_pitch': (-.95,.65), 'knee': (-.1,1.35),
            'ankle_pitch': (-.85,.5), 'ankle_roll': (-.4,.4)}
DT = .004
DECIMATION = 5
POLICY_DT = DT * DECIMATION
PERIOD = .56
FOOT_BODIES = ('foot', 'foot_2')  # right, left


def limit_configuration():
    """Prefer URDF limits; explicitly label the converter's legacy-range fallback."""
    root = ET.parse(URDF).getroot()
    reference = None
    bounds, sources = {}, {}
    for joint in root.findall('joint'):
        if joint.get('type') in ('fixed', 'floating'):
            continue
        name = MOZI_V1_JOINT_MAP[joint.get('name')]
        limit = joint.find('limit')
        lower, upper = float(limit.get('lower')), float(limit.get('upper'))
        if not np.isfinite([lower, upper]).all() or lower > upper:
            raise ValueError(f'Invalid URDF limits: {name}')
        if lower == upper:
            if reference is None:
                reference = mujoco.MjModel.from_xml_path(str(XML))
            lower, upper = reference.joint(name).range
            sources[name] = 'reference_range_unverified_for_current_cad'
        else:
            sources[name] = CAD_LIMIT_SOURCE
        if not lower <= 0. <= upper:
            raise ValueError(f'Zero HOME is outside limits: {name}')
        bounds[name] = (float(lower), float(upper))
    if set(bounds) != set(HOME):
        raise ValueError('Expected the mapped 19-joint Mozi V1 model')
    return bounds, sources


def urdf_limits():
    """Effective simulation limits; audit() records per-joint provenance."""
    return limit_configuration()[0]


def limits():
    hard = urdf_limits()
    out = {}
    for n in JOINTS:
        kind = n.split('_', 1)[1]
        lo, hi = ENVELOPE.get(kind, (-.65, 0.) if n.startswith('right') else (0.,.65))
        out[n] = (max(lo, hard[n][0]), min(hi, hard[n][1]))
    return out


def robot_spec():
    """Build current URDF geometry/inertia, without a generated XML cache."""
    from .urdf_builder import build, reference_joint_dynamics
    spec = build(variant='mozi-v1', spec_only=True, joint_limits=urdf_limits(),
                 home=HOME, joint_dynamics=reference_joint_dynamics())
    spec.modelname = MODEL_ID
    spec.option.timestep = DT
    sites = {site.name: site for site in spec.sites}
    for body in spec.bodies:
        for geom in body.geoms:
            if geom.contype or geom.conaffinity:
                geom.friction = [.8, .005, .0001]
                geom.condim = 3
                if body.name in FOOT_BODIES:
                    geom.name = ('right' if body.name == 'foot' else 'left') + '_sole_collision'
                    geom.priority = 1
        if body.name in FOOT_BODIES:
            side = 'right' if body.name == 'foot' else 'left'
            source = sites[f'{side}_foot']
            site = body.add_site(name=f'{side}_sole')
            site.pos = source.pos.copy()
            site.quat = source.quat.copy()
            site.size = [.003, .003, .003]
    return spec


def standing_height(pose):
    """Root height that puts the lower sole 1 mm above the floor for a joint pose."""
    m = robot_spec().compile(); d = mujoco.MjData(m)
    for n, q in pose.items(): d.qpos[m.jnt_qposadr[m.joint(n).id]] = q
    mujoco.mj_forward(m, d)
    bottom = min(d.site_xpos[m.site(s).id,2] for s in ('right_sole','left_sole'))
    return float(-bottom + .001)


@lru_cache(maxsize=1)
def home_height():
    return standing_height(HOME)


def audit():
    from .urdf_builder import BODY_MAP
    m = robot_spec().compile(); d = mujoco.MjData(m)
    h = home_height(); d.qpos[2] = h
    for n,q in HOME.items(): d.qpos[m.jnt_qposadr[m.joint(n).id]] = q
    mujoco.mj_forward(m,d)
    hard, sources = limit_configuration()
    for name, bounds in hard.items():
        if not np.array_equal(m.joint(name).range, bounds):
            raise ValueError(f'URDF/MJCF limit mismatch: {name}')
    root = ET.parse(URDF).getroot()
    urdf_mass = sum(float(x.get('value')) for x in root.findall('./link/inertial/mass'))
    assert abs(m.body_mass.sum() - urdf_mass) < 1e-6
    assert np.all(m.body_inertia[1:] > 0)
    link_checks = {}
    omitted_frames = []
    for link in root.findall('link'):
        inertial = link.find('inertial')
        if inertial is None: continue
        name = link.get('name')
        mass = float(inertial.find('mass').get('value'))
        a = {k: float(v) for k, v in inertial.find('inertia').attrib.items()}
        inertia = np.array([[a['ixx'], a['ixy'], a['ixz']],
                            [a['ixy'], a['iyy'], a['iyz']],
                            [a['ixz'], a['iyz'], a['izz']]])
        try: body = m.body(BODY_MAP.get(name, name))
        except KeyError:
            # CAD exports include four 1e-9 kg, zero-inertia frame links.
            if mass > 1e-8 or np.any(inertia):
                raise ValueError(f'Missing massive URDF body: {name}')
            omitted_frames.append(name)
            continue
        origin = inertial.find('origin')
        rpy = np.fromstring(origin.get('rpy', '0 0 0'), sep=' ')
        quat = np.zeros(4); mujoco.mju_euler2Quat(quat, rpy, 'xyz')
        rotation = np.zeros(9); mujoco.mju_quat2Mat(rotation, quat)
        rotation = rotation.reshape(3, 3)
        expected_inertia = rotation @ inertia @ rotation.T
        principal_rotation = np.zeros(9); mujoco.mju_quat2Mat(principal_rotation, body.iquat)
        principal_rotation = principal_rotation.reshape(3, 3)
        actual_inertia = principal_rotation @ np.diag(body.inertia) @ principal_rotation.T
        com = np.fromstring(origin.get('xyz', '0 0 0'), sep=' ')
        # MuJoCo reconstructs the tensor from principal moments and a quaternion.
        inertia_error = np.linalg.norm(actual_inertia - expected_inertia)
        inertia_tolerance = 1e-6 * np.linalg.norm(expected_inertia)
        if not (np.allclose(body.mass, mass, atol=1e-9, rtol=1e-6)
                and np.allclose(body.ipos, com, atol=1e-8)
                and inertia_error <= inertia_tolerance):
            raise ValueError(f'URDF/MJCF inertia mismatch: {name}')
        if np.linalg.eigvalsh(inertia).min() <= 0:
            raise ValueError(f'Nonpositive inertia: {name}')
        link_checks[name] = {'mass_kg': mass, 'com_m': com.tolist(),
                            'inertia_max_error': float(np.max(np.abs(actual_inertia-expected_inertia)))}
    return {'model_id': MODEL_ID, 'urdf': str(URDF), 'limit_sources': sources,
            'mass_kg':float(m.body_mass.sum()), 'urdf_mass_kg':urdf_mass,
            'link_inertia_checks':link_checks, 'omitted_massless_frames':omitted_frames,
            'home_root_height_m':h, 'home_com_m':d.subtree_com[m.body('trunk').id].tolist(),
            'dof':m.nv-6, 'action_dof':len(JOINTS), 'urdf_limits':hard,
            'task_limits':limits(), 'joint_names':JOINTS, 'home':HOME, 'action_scale':SCALE,
            'policy_hz':1/POLICY_DT, 'physics_dt':DT, 'gait_period_s':PERIOD,
            'sole_positions':{s:d.site_xpos[m.site(s).id].tolist() for s in ('right_sole','left_sole')}}

if __name__ == '__main__':
    print(json.dumps(audit(), indent=2))
