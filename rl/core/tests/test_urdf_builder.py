"""Model construction has explicit inputs and no dependency on historical experiments."""
import ast
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np


class UrdfBuilderTests(unittest.TestCase):
    def test_reference_joint_dynamics_preserve_historical_fit(self):
        from rl.core.urdf_builder import reference_joint_dynamics
        self.assertEqual(reference_joint_dynamics(), {
            'damping': 0.0003101648214055195,
            'frictionloss': 0.015803365327573494,
            'armature': 0.0017819049974475338,
        })

    def test_runtime_imports_and_dynamic_class_paths_have_no_historical_dependency(self):
        from rl.core.urdf_builder import ROOT as root
        self.assertFalse((root/'mozi').exists())
        # Historical manifest keys are data: the validator reads the current BAM file.
        historical_key = 'mozi/params/1910_m6.json'
        for package in ('rl',):
            for path in (root/package).rglob('*.py'):
                if any(part in ('runs', 'outputs', 'tests', '__pycache__') for part in path.parts):
                    continue
                for node in ast.walk(ast.parse(path.read_text())):
                    names = ([node.module or ''] if isinstance(node, ast.ImportFrom)
                             else [alias.name for alias in node.names] if isinstance(node, ast.Import) else [])
                    self.assertFalse(any(name.split('.')[0] == 'mozi' for name in names), str(path))
                    if isinstance(node, ast.Constant) and isinstance(node.value, str):
                        value = node.value
                        # Versioned JSON schema IDs are data, independent of Python imports.
                        self.assertFalse(value.startswith(('mozi.', 'mozi:')) and '/' not in value,
                                         f'{path}:{node.lineno}: {value}')
                        if value.startswith('mozi/'):
                            self.assertEqual(value, historical_key, f'{path}:{node.lineno}')

    def test_builder_works_without_historical_package_or_task_model(self):
        script='''
import importlib.abc, sys
class BlockDependencies(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in ('mozi','bam','mjlab','torch') or fullname.startswith(('rl.tasks','rl.core.model','rl.core.servo')):
            raise AssertionError('Builder imported ' + fullname)
sys.meta_path.insert(0,BlockDependencies())
from rl.core.urdf_builder import build, JOINT_MAP, reference_joint_dynamics
home=dict.fromkeys(JOINT_MAP.values(),0.)
spec=build(home=home,joint_dynamics=reference_joint_dynamics(),spec_only=True)
assert spec.compile().nq == 26
'''
        result=subprocess.run([sys.executable,'-B','-c',script],capture_output=True,text=True)
        self.assertEqual(result.returncode,0,result.stderr)

    def test_model_does_not_import_historical_package(self):
        script='''
import importlib.abc, sys
class BlockHistorical(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'mozi' or fullname.startswith('mozi.'):
            raise AssertionError('Runtime imported ' + fullname)
sys.meta_path.insert(0,BlockHistorical())
from rl.core import model
assert model.robot_spec().compile().nq == 26
assert model.home_height() > 0
'''
        result=subprocess.run([sys.executable,'-B','-c',script],capture_output=True,text=True)
        self.assertEqual(result.returncode,0,result.stderr)

    def test_explicit_joint_dynamics_are_applied_without_mutating_inputs(self):
        from rl.core.urdf_builder import build,JOINT_MAP,_train_reference
        home=dict.fromkeys(JOINT_MAP.values(),0.)
        limits=_train_reference()[0]
        original={k:v.copy() for k,v in limits.items()}
        dynamics=dict(damping=.111,frictionloss=.022,armature=.003)
        model=build(home=home,joint_dynamics=dynamics,joint_limits=limits,spec_only=True).compile()
        for name in home:
            idx=model.joint(name).dofadr[0]
            self.assertEqual(model.dof_damping[idx],.111)
            self.assertEqual(model.dof_frictionloss[idx],.022)
            self.assertEqual(model.dof_armature[idx],.003)
        self.assertEqual(dynamics,dict(damping=.111,frictionloss=.022,armature=.003))
        self.assertTrue(all(q==0 for q in home.values()))
        for name in limits: np.testing.assert_array_equal(original[name],limits[name])
        with self.assertRaises(TypeError): build(joint_dynamics=dynamics,spec_only=True)
        with self.assertRaises(TypeError): build(home=home,spec_only=True)

    def test_builder_file_output_matches_in_memory_geometry(self):
        import mujoco
        from rl.core import model as zero
        from rl.core import urdf_builder as builder
        kw = dict(home=zero.HOME, joint_dynamics=builder.reference_joint_dynamics())
        with tempfile.TemporaryDirectory() as d, patch.object(builder, 'OUT_DIR', Path(d)):
            path = builder.build(**kw)
            self.assertEqual(path, Path(d)/'robot_mz1106.xml')
            saved = mujoco.MjModel.from_xml_path(str(path))
            spec = builder.build(spec_only=True, **kw)
            # Compare after the same XML serialization and precision rounding.
            current_xml = Path(d)/'current.xml'
            current_xml.write_text(spec.to_xml())
            current = mujoco.MjModel.from_xml_path(str(current_xml))
            for field in ('body_mass', 'body_inertia', 'jnt_range', 'dof_damping', 'dof_armature',
                          'dof_frictionloss', 'exclude_signature', 'site_pos', 'site_quat'):
                np.testing.assert_array_equal(getattr(saved,field), getattr(current,field))

    def test_mozi_v1_mjcf_actuators_follow_documented_joint_tree(self):
        import mujoco
        from rl.core.model import HOME, robot_spec
        from rl.core import urdf_builder as builder

        # See section C of the MOZI V1 joint-order reference dated 2026-11-19.
        expected = ('head',) + tuple(
            f'{side}_{joint}'
            for side in ('right', 'left')
            for joint in ('shoulder_pitch', 'shoulder_roll', 'elbow', 'hip_pitch', 'hip_roll',
                          'hip_yaw', 'knee', 'ankle_pitch', 'ankle_roll')
        )
        with tempfile.TemporaryDirectory() as d, patch.object(builder, 'OUT_DIR', Path(d)):
            output = builder.build(variant='mozi-v1', home=HOME,
                                   joint_dynamics=builder.reference_joint_dynamics())
            training_output = Path(d) / 'robot.xml'
            training_output.write_text(robot_spec().to_xml())
            for path in (output, training_output):
                with self.subTest(path=path.name):
                    model = mujoco.MjModel.from_xml_path(str(path))
                    hinges = np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_HINGE)
                    self.assertEqual(tuple(model.joint(i).name for i in hinges), expected)
                    np.testing.assert_array_equal(model.actuator_trnid[:, 0], hinges)

    def test_snapshots_track_core_builder_and_parameters(self):
        from rl.core.runtime import snapshot_sources
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);hashes=snapshot_sources(root)
            for path in ('rl/__init__.py', 'rl/core/__init__.py', 'rl/scripts/__init__.py',
                         'rl/core/model.py', 'rl/tasks/standup/env.py', 'rl/core/urdf_builder.py',
                         'rl/scripts/train.py', 'rl/tasks/standup/dagger.py',
                         'rl/distributions.py', 'rl/symmetry.py'):
                self.assertIn(path, hashes)
            self.assertFalse(any({'runs', 'tests'} & set(Path(name).parts) for name in hashes))
            self.assertIn('bam/1910_hd1910A_sts3215.json',hashes)
            self.assertFalse(any(n.startswith('mozi/') for n in hashes))
            for name,digest in hashes.items():
                self.assertEqual(hashlib.sha256((root/name).read_bytes()).hexdigest(),digest)


if __name__=='__main__': unittest.main()
