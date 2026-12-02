"""Pure inference contract; no serial port or real robot torque is enabled here."""
import json
from pathlib import Path
import numpy as np
import onnxruntime as ort
from .model import JOINTS, HOME, SCALE, PERIOD, POLICY_DT, limits

# mjlab's standard velocity export (`--stage official`, upstream src/agents/walk.onnx).
MJLAB_OBSERVATIONS='base_ang_vel,projected_gravity,joint_pos,joint_vel,actions,command'


def mozi_contract():
    """65D obs with gait phase, gyro in trunk frame, per-joint scale, targets clipped to the task envelope."""
    bounds=limits()
    return {'kind':'mozi-v1','obs_dim':65,'phase':True,'gyro':'trunk','clip':3.,
            'home':np.array([HOME[n] for n in JOINTS]),'scale':np.array([SCALE[n] for n in JOINTS]),
            'bounds':np.array([bounds[n] for n in JOINTS])}


class Policy:
    def __init__(self,path):
        options=ort.SessionOptions();options.intra_op_num_threads=1;options.inter_op_num_threads=1
        self.session=ort.InferenceSession(str(path),sess_options=options,providers=['CPUExecutionProvider'])
        self.meta=self.session.get_modelmeta().custom_metadata_map
        if 'contract_version' not in self.meta and self.meta.get('observation_names')==MJLAB_OBSERVATIONS:
            self._init_mjlab(); return
        self.contract=mozi_contract()
        if self.meta.get('contract_version')!='mozi-v1':
            raise ValueError('Policy contract mismatch; do not load old 63D policy as a 65D policy')
        if tuple(self.meta['joint_names'].split(','))!=JOINTS: raise ValueError('Joint ordering mismatch')
        if self.session.get_inputs()[0].shape != [1,65]: raise ValueError('Expected [1,65] observations')
        expected=np.array([HOME[n] for n in JOINTS])
        actual=np.fromstring(self.meta['default_joint_pos'],sep=',')
        if not np.allclose(actual,expected): raise ValueError('HOME mismatch: use the model snapshot from this policy run')
        if not np.allclose(np.fromstring(self.meta['action_scale'],sep=','),[SCALE[n] for n in JOINTS]): raise ValueError('Action scale mismatch')
        if abs(float(self.meta['gait_period_s'])-PERIOD)>1e-8: raise ValueError('Phase period mismatch')
        from .model import POLICY_DT
        import json
        if abs(float(self.meta['policy_dt'])-POLICY_DT)>1e-8: raise ValueError('Policy frequency mismatch')
        stored_limits = json.loads(self.meta['joint_limits'])
        if set(stored_limits) != set(JOINTS) or any(not np.allclose(stored_limits[n], limits()[n]) for n in JOINTS):
            raise ValueError('Task joint limit mismatch')
        if self.session.get_outputs()[0].shape != [1,18]: raise ValueError('Expected [1,18] actions')

    def _init_mjlab(self):
        """63D obs without phase, IMU-frame gyro, target = default + scale * action, no clipping."""
        from .model import urdf_limits
        names=self.meta['joint_names'].split(',')
        if tuple(names)!=('head',)+JOINTS: raise ValueError('Joint ordering mismatch')
        if self.session.get_inputs()[0].shape!=[1,63] or self.session.get_outputs()[0].shape!=[1,18]:
            raise ValueError('Expected [1,63] -> [1,18]')
        default=dict(zip(names,np.fromstring(self.meta['default_joint_pos'],sep=',')))
        scale=np.broadcast_to(np.fromstring(self.meta['action_scale'],sep=','),(18,)).copy()
        hard=urdf_limits()
        self.contract={'kind':'mjlab-velocity','obs_dim':63,'phase':False,'gyro':'imu','clip':None,
                       'home':np.array([default[n] for n in JOINTS]),'scale':scale,
                       'bounds':np.array([hard[n] for n in JOINTS])}

    def __call__(self,obs):
        x=np.asarray(obs,dtype=np.float32)
        n=self.contract['obs_dim']
        if x.shape!=(n,) or not np.isfinite(x).all(): raise ValueError(f'Expected finite {n}D observation')
        out=self.session.run(None,{self.session.get_inputs()[0].name:x[None]})[0][0]
        if not np.isfinite(out).all(): raise FloatingPointError('Nonfinite policy action')
        clip=self.contract['clip']
        return out if clip is None else np.clip(out,-clip,clip)

    def targets(self,obs):
        c=self.contract; q=np.clip(c['home']+c['scale']*self(obs),c['bounds'][:,0],c['bounds'][:,1])
        return {'head':0.,**{n:float(v) for n,v in zip(JOINTS,q)}}
