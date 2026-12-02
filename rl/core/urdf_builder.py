"""URDF-to-MuJoCo geometry construction with explicit pose and joint dynamics.

Preserves the CAD masses/inertias/meshes, kinematic chains and reference sensor frames,
and the original zero/HOME collision exclusions. Robot-specific task limits and
HOME are supplied by the caller. Initial damping/friction/armature values come
from the original reference fit; the actual BAM control model is chosen elsewhere.
"""
import struct
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
import mujoco

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / 'model'
PKG = ROOT / 'MZ_Panda_1105.SLDASM'
URDF = PKG / 'urdf' / 'MZ_Panda_1105.SLDASM.urdf'
MOZI_V1_URDF = MODEL_DIR / 'urdf' / 'MOZI-V1.0-1119-1801.SLDASM.urdf'
MOZI_V1_MESHES = MODEL_DIR / 'meshes'
TRAIN_XML = MODEL_DIR / 'mjcf' / 'robot_moziv1.0.xml'
OUT_DIR = ROOT / 'rl' / 'outputs' / 'models'
MEASURED_MASS = .975                               # whole robot with battery (user, 2026-11-06)
BATTERY = dict(pos=(.005, 0., .051), size=(.035, .060, .020))   # centre in the base_link frame (default: base COM)
JOINT_DYN = dict(damping=.041, frictionloss=.013, armature=.0018)  # robot.xml class hd1910


def reference_joint_dynamics():
    """Initial model fields from the original fit, independent of the runtime motor law."""
    return dict(
        damping=0.0003101648214055195,
        frictionloss=0.015803365327573492,
        armature=0.0017819049974475338,
    )


VARIANTS = {
    'mz_panda': dict(meshes=PKG / 'meshes', urdf=URDF, battery=True, joint_dyn=lambda: JOINT_DYN),
    'mz1106': dict(meshes=MOZI_V1_MESHES, urdf=MOZI_V1_URDF,
                   battery=False, joint_dyn=reference_joint_dynamics),
    'mozi-v1': dict(meshes=MOZI_V1_MESHES, urdf=MOZI_V1_URDF, battery=False, joint_dyn=reference_joint_dynamics),
}
JOINT_MAP = {
    'head1': 'head',
    'r-arm-ji': 'right_shoulder_pitch', 'r-arm-j2': 'right_shoulder_roll', 'r-arm-j3': 'right_elbow',
    'l-arm-j1': 'left_shoulder_pitch', 'l-arm-j2': 'left_shoulder_roll', 'l-arm-j3': 'left_elbow',
    'r-leg-j1': 'right_hip_yaw', 'r-leg-j2': 'right_hip_roll', 'r-leg-j3': 'right_hip_pitch', 'r-leg-j4': 'right_knee',
    'r-leg-j5': 'right_ankle_pitch', 'r-leg-j6': 'right_ankle_roll',
    'l-leg-j1': 'left_hip_yaw', 'l-leg-j2': 'left_hip_roll', 'l-leg-j3': 'left_hip_pitch', 'l-leg-j4': 'left_knee',
    'l-leg-j5': 'left_ankle_pitch', 'l-leg-j6': 'left_ankle_roll'}
JOINT_MAP.update({name: name for name in JOINT_MAP.values()})
MOZI_V1_JOINT_MAP = {
    'head': 'head',
    **{f'{prefix}-{part}-{index}': f'{side}_{name}'
       for prefix, side in (('r', 'right'), ('l', 'left'))
       for part, names in (
           ('arm', ('shoulder_pitch', 'shoulder_roll', 'elbow')),
           ('leg', ('hip_pitch', 'hip_roll', 'hip_yaw', 'knee', 'ankle_pitch', 'ankle_roll')),
       )
       for index, name in enumerate(names, start=1)},
}
# Recent exports already use the semantic joint names. Keep older CAD exports readable.
MOZI_V1_JOINT_MAP.update({name: name for name in MOZI_V1_JOINT_MAP.values()})
MOZI_V1_BRANCH_ORDER = (
    'head', 'right_shoulder_pitch', 'right_hip_pitch', 'left_shoulder_pitch', 'left_hip_pitch',
)
BODY_MAP = {
    'base_link': 'trunk', 'body_imu': 'trunk', 'rright_hip_roll': 'right_hip_roll',
    'r-leg-6': 'foot', 'l-leg-6': 'foot_2', 'right_ankle_roll': 'foot', 'left_ankle_roll': 'foot_2',
}   # the rest keep their URDF names
FOOT = {'r-leg-6': 'right', 'l-leg-6': 'left', 'right_ankle_roll': 'right', 'left_ankle_roll': 'left'}


def _v(s): return np.array([float(x) for x in s.split()])


def _origin(element):
    origin = element.find('origin')
    pos = _v(origin.get('xyz', '0 0 0'))
    quat = np.empty(4)
    mujoco.mju_euler2Quat(quat, _v(origin.get('rpy', '0 0 0')), 'xyz')
    return pos, quat


def stl_vertices(path):
    b = Path(path).read_bytes(); n = struct.unpack('<I', b[80:84])[0]
    return np.frombuffer(b[84:84 + n * 50], dtype=np.dtype([('n', '<3f4'), ('v', '<9f4'), ('x', '<u2')]))['v'].reshape(-1, 3)


def _train_order(reference_xml=TRAIN_XML):
    """Joint names in the training model's order (mjlab orders observations / actions by it)."""
    m = mujoco.MjModel.from_xml_path(str(reference_xml))
    return [m.joint(j).name for j in range(m.njnt) if m.jnt_type[j] == 3]


def _train_reference(reference_xml=TRAIN_XML):
    """Training model at the zero pose: joint ranges, imu site (trunk frame), foot site quat (world, = foot frame here)."""
    m = mujoco.MjModel.from_xml_path(str(reference_xml)); d = mujoco.MjData(m); mujoco.mj_forward(m, d)
    tr = m.body('trunk').id; R = d.xmat[tr].reshape(3, 3); p = d.xpos[tr]
    ranges = {m.joint(j).name: m.jnt_range[j].copy() for j in range(m.njnt) if m.jnt_type[j] == 3}
    s = m.site('imu').id; q = np.zeros(4); mujoco.mju_mat2Quat(q, (R.T @ d.site_xmat[s].reshape(3, 3)).ravel())
    imu = (R.T @ (d.site_xpos[s] - p), q.copy())
    fq = {}
    for side in ('right', 'left'):
        s = m.site(f'{side}_foot').id; q = np.zeros(4); mujoco.mju_mat2Quat(q, (R.T @ d.site_xmat[s].reshape(3, 3)).ravel())
        fq[side] = q.copy()
    hip = m.joint('right_hip_yaw').id; hip_train = R.T @ (d.xanchor[hip] - p)
    return ranges, imu, fq, hip_train


def build(battery_x=None, out=None, variant='mz1106', *, home, joint_dynamics,
          spec_only=False, joint_limits=None, reference_xml=TRAIN_XML):
    """Write the MZ_Panda MJCF (battery centre at base_link-frame x = battery_x m; VARIANTS[variant]) and return its path."""
    V = VARIANTS[variant]; meshes, urdf = V['meshes'], V['urdf']; jdyn = dict(joint_dynamics)
    r = ET.parse(urdf).getroot()
    is_mozi_v1 = variant == 'mozi-v1'
    joint_map = MOZI_V1_JOINT_MAP if is_mozi_v1 else JOINT_MAP
    joints = {joint_map[j.get('name')]: j for j in r.findall('joint')}
    ranges, (imu_pos, imu_quat), foot_quat, hip_train = _train_reference(reference_xml)
    if joint_limits is not None:
        ranges = joint_limits
    elif is_mozi_v1:
        ranges = {name: [float(j.find('limit').get(key)) for key in ('lower', 'upper')]
                  for name, j in joints.items()}
    links = {l.get('name'): l for l in r.findall('link')}
    children = {}
    for j in r.findall('joint'):
        children.setdefault(j.find('parent').get('link'), []).append(j)
    spec = mujoco.MjSpec()
    spec.modelname = 'mz_panda'; spec.compiler.degree = False
    spec.compiler.inertiafromgeom = mujoco.mjtInertiaFromGeom.mjINERTIAFROMGEOM_FALSE
    spec.meshdir = str(meshes.resolve())
    spec.option.timestep = .005
    root_link = 'base_link' if 'base_link' in links else 'body_imu'
    is_mozi_chain = is_mozi_v1 or root_link == 'body_imu'
    # The CAD exports omit the IMU. Transfer its reference offset using the first hip anchor.
    hip_name = 'right_hip_pitch' if is_mozi_chain else 'right_hip_yaw'
    hip_urdf = _origin(joints[hip_name])[0]
    off = np.array([0., 0., hip_urdf[2] - hip_train[2]])
    if is_mozi_chain:
        left_hip = _origin(joints['left_hip_pitch'])[0]
        off[:2] = ((hip_urdf + left_hip) / 2)[:2] - [hip_train[0], 0.]

    def mesh_path(geometry):
        fn = geometry.find('geometry/mesh').get('filename')
        if fn.startswith('package://'):
            return meshes / fn.split('/meshes/', 1)[1]
        return urdf.parent / fn

    def fill(body, link):
        i = link.find('inertial'); it = i.find('inertia')
        if _v(i.find('origin').get('rpy')).any(): raise ValueError('URDF inertial with rotation is not handled')
        body.explicitinertial = True
        body.mass = float(i.find('mass').get('value')); body.ipos = _v(i.find('origin').get('xyz'))
        body.fullinertia = [float(it.get(k)) for k in ('ixx', 'iyy', 'izz', 'ixy', 'ixz', 'iyz')]
        lname = link.get('name')
        visual, collision = link.find('visual'), link.find('collision')
        visual_file, collision_file = mesh_path(visual), mesh_path(collision)
        spec.add_mesh(name=lname, file=str(visual_file))
        collision_mesh = lname
        if collision_file != visual_file:
            collision_mesh = f'{lname}_collision'
            spec.add_mesh(name=collision_mesh, file=str(collision_file))
        g = body.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=lname, group=2,
                          contype=0, conaffinity=0, rgba=[.7, .7, .75, 1])
        g.pos, g.quat = _origin(visual)
        c = body.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=collision_mesh, group=3)
        c.pos, c.quat = _origin(collision)
        c.name = f'{FOOT[lname]}_foot_collision_1' if lname in FOOT else f'{BODY_MAP.get(lname, lname)}_collision'
        if lname in FOOT:                                       # sole site: centre of the bottom of the foot mesh
            rotation = np.empty(9); mujoco.mju_quat2Mat(rotation, c.quat)
            v = stl_vertices(collision_file) @ rotation.reshape(3, 3).T + c.pos
            lo, hi = v.min(0), v.max(0)
            s = body.add_site(name=f'{FOOT[lname]}_foot'); s.pos = [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]]
            s.quat = foot_quat[FOOT[lname]]; s.size = [.003, .003, .003]; s.group = 3

    # Mozi V1 uses the documented root branch order and the URDF chain within each branch.
    order = MOZI_V1_BRANCH_ORDER if is_mozi_v1 else _train_order(reference_xml)

    def add_children(parent_body, lname):
        branch = children.get(lname, ())
        if lname == root_link or not is_mozi_v1:
            branch = sorted(branch, key=lambda j: order.index(joint_map[j.get('name')]))
        for j in branch:
            cl = j.find('child').get('link'); b = parent_body.add_body(name=BODY_MAP.get(cl, cl))
            b.pos, b.quat = _origin(j)
            jn = joint_map[j.get('name')]; jt = b.add_joint(name=jn, type=mujoco.mjtJoint.mjJNT_HINGE)
            jt.axis = _v(j.find('axis').get('xyz')); jt.range = ranges[jn]; jt.limited = mujoco.mjtLimited.mjLIMITED_TRUE
            jt.damping = [jdyn['damping'], 0, 0]; jt.frictionloss = jdyn['frictionloss']; jt.armature = jdyn['armature']
            fill(b, links[cl]); add_children(b, cl)

    trunk = spec.worldbody.add_body(name='trunk'); trunk.add_freejoint(name='trunk_freejoint')
    fill(trunk, links[root_link])
    s = trunk.add_site(name='body'); s.group = 3
    s = trunk.add_site(name='imu'); s.pos = imu_pos + off; s.quat = imu_quat; s.group = 3
    add_children(trunk, root_link)
    urdf_mass = sum(float(l.find('inertial/mass').get('value')) for l in links.values())
    if V['battery']:
        mb = MEASURED_MASS - urdf_mass; a, w, h = BATTERY['size']
        bat = trunk.add_body(name='battery'); bat.pos = [BATTERY['pos'][0] if battery_x is None else battery_x, *BATTERY['pos'][1:]]
        bat.explicitinertial = True; bat.mass = mb; bat.inertia = [mb / 12 * (w * w + h * h), mb / 12 * (a * a + h * h), mb / 12 * (a * a + w * w)]
    # BAM computes torque in joint tree order, so ctrl slots must follow the same order.
    for n in (j.name for j in spec.joints if j.type == mujoco.mjtJoint.mjJNT_HINGE):
        act = spec.add_actuator(name=n, target=n); act.trntype = mujoco.mjtTrn.mjTRN_JOINT; act.gear = [1, 0, 0, 0, 0, 0]
    for t, n, kw in (('framequat', 'orientation', {}), ('gyro', 'angular-velocity', {}), ('gyro', 'imu_ang_vel', {}),
                     ('velocimeter', 'imu_lin_vel', {}), ('accelerometer', 'imu_accel', {})):
        se = spec.add_sensor(); se.name = n; se.type = getattr(mujoco.mjtSensor, f'mjSENS_{t.upper()}')
        se.objtype = mujoco.mjtObj.mjOBJ_SITE; se.objname = 'imu'
    se = spec.add_sensor(); se.name = 'root_angmom'; se.type = mujoco.mjtSensor.mjSENS_SUBTREEANGMOM
    se.objtype = mujoco.mjtObj.mjOBJ_BODY; se.objname = 'trunk'
    # contact exclusions for geoms that already overlap at the zero / HOME pose (CAD housings at joints)
    m = spec.compile()
    hinge_ids = np.flatnonzero(m.jnt_type == mujoco.mjtJoint.mjJNT_HINGE)
    actuator_joints = m.actuator_trnid[:, 0]
    if not np.array_equal(actuator_joints, hinge_ids):
        raise RuntimeError(f'{variant}: actuator targets {actuator_joints.tolist()} '
                           f'do not match hinge joint order {hinge_ids.tolist()}')
    d = mujoco.MjData(m); pairs = set()
    for pose in ({}, home):
        mujoco.mj_resetData(m, d); d.qpos[2] = 1.
        for n, q in pose.items(): d.qpos[m.jnt_qposadr[m.joint(n).id]] = q
        mujoco.mj_forward(m, d)
        for c in d.contact[:d.ncon]:
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            if b1 and b2: pairs.add(tuple(sorted((m.body(b1).name, m.body(b2).name))))
    for b1, b2 in sorted(pairs): spec.add_exclude(bodyname1=b1, bodyname2=b2)
    if spec_only:
        return spec
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    xml = spec.to_xml()
    if V['battery']:
        bx = bat.pos[0]
        out = Path(out or OUT_DIR / f'robot_mz_panda_bx{round(bx * 1000):+d}.xml')
        bnote = f'battery {mb * 1000:.1f} g at base_link x = {bx * 1000:+.1f} mm'
    else:
        out = Path(out or OUT_DIR / f'robot_{variant}.xml')
        bnote = f'no battery body (URDF total {urdf_mass * 1000:.1f} g, battery taken to be in base_link)'
    note = (f'<!-- {variant} built from {urdf.parent.parent.name}/urdf/{urdf.name} by rl/core/urdf_builder.py: URDF geometry / '
            f'inertia unchanged; {bnote}; joint damping / frictionloss / armature {jdyn}; excluded overlapping pairs '
            f'at zero/HOME pose: {sorted(pairs)} -->\n')
    out.write_text(note + xml)
    return out


def standing_height(xml, *, home):
    """Root height that puts the lower foot site 1 mm above the floor in the HOME pose."""
    m = mujoco.MjModel.from_xml_path(str(xml)); d = mujoco.MjData(m)
    for n, q in home.items(): d.qpos[m.jnt_qposadr[m.joint(n).id]] = q
    mujoco.mj_forward(m, d)
    return float(-min(d.site_xpos[m.site(s).id, 2] for s in ('right_foot', 'left_foot')) + .001)


def fix_robot_spec(spec):
    """rl.core.model.robot_spec() post-fix for MZ_Panda: it puts the right/left_sole sites at the first foot collision
    geom's origin (a box there in robot.xml, the foot mesh here); move them onto the foot-mesh bottom sites."""
    sites = {s.name: s for s in spec.sites}
    for side in ('right', 'left'):
        if f'{side}_sole' in sites and f'{side}_foot' in sites:
            sites[f'{side}_sole'].pos = sites[f'{side}_foot'].pos.copy(); sites[f'{side}_sole'].quat = sites[f'{side}_foot'].quat.copy()
    return spec

