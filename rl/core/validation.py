"""Shared gait acceptance: do not count ground-contact chatter as footsteps."""
import numpy as np


class EpisodeMetrics:
    def __init__(self, initial, dt):
        self.dt = dt
        self.start = np.asarray(initial['position']).copy()
        self.previous_position = self.start.copy()
        self.previous_contact = np.asarray(initial['contact'], dtype=bool).copy()
        self.previous_feet = np.asarray(initial['feet_position']).copy()
        self.air_time = np.zeros(2)
        self.air_peak = np.zeros(2)
        self.touchdowns = np.zeros(2, dtype=int)
        self.steps = np.zeros(2, dtype=int)
        self.sequence = []
        self.velocities = []
        self.yaw_rates = []
        self.heights = []
        self.slips = []
        self.flight = []
        self.limit_excess = []

    def update(self, info):
        contact = np.asarray(info['contact'], dtype=bool)
        height = np.asarray(info['foot_height'])
        pos = np.asarray(info['position'])
        feet = np.asarray(info['feet_position'])
        velocity = np.asarray(info['rotation']).T @ ((pos-self.previous_position)/self.dt)
        self.velocities.append(velocity)
        self.yaw_rates.append(info['yaw_rate'])
        self.heights.append(height.copy())
        self.air_time[~contact] += self.dt
        self.air_peak[~contact] = np.maximum(self.air_peak[~contact], height[~contact])
        landed = contact & ~self.previous_contact
        self.touchdowns += landed
        valid = landed & (self.air_time >= .06-1e-8) & (self.air_peak >= .005)
        self.steps += valid
        self.sequence.extend(np.flatnonzero(valid).tolist())
        self.air_time[contact] = 0
        self.air_peak[contact] = 0
        # Exclude the landing impulse; measure slip on established stance.
        stance = contact & self.previous_contact
        speed = np.linalg.norm((feet-self.previous_feet)[:,:2], axis=1)/self.dt
        self.slips.extend(speed[stance].tolist())
        self.flight.append(not contact.any())
        self.limit_excess.append(info.get('joint_limit_excess', 0.))
        self.previous_contact = contact.copy()
        self.previous_feet = feet.copy()
        self.previous_position = pos.copy()

    def result(self, seed, survived, command):
        if not self.velocities: raise ValueError('Empty evaluation episode')
        velocity = np.asarray(self.velocities)
        alternating = np.diff(self.sequence) != 0
        return {'seed': seed, 'survived': bool(survived), 'duration_s': len(velocity)*self.dt,
                'displacement_m': (self.previous_position-self.start).tolist(),
                'mean_velocity': velocity.mean(0).tolist(),
                'velocity_rmse': float(np.sqrt(np.square(velocity[:,:2]-np.asarray(command)[:2]).mean())),
                'mean_yaw_rate': float(np.mean(self.yaw_rates)),
                'touchdowns': self.touchdowns.tolist(), 'valid_steps': self.steps.tolist(),
                'alternation_fraction': float(np.mean(alternating)) if len(alternating) else 0.,
                'foot_clearance_max_m': np.max(self.heights, axis=0).tolist(),
                'mean_stance_slip_m_s': float(np.mean(self.slips)) if self.slips else 0.,
                'flight_fraction': float(np.mean(self.flight)),
                'max_task_limit_excess_rad': float(max(self.limit_excess))}


def acceptance(records, command, seconds):
    survival = float(np.mean([r['survived'] for r in records]))
    mean_v = np.mean([r['mean_velocity'] for r in records], axis=0)
    moving = np.linalg.norm(command[:2]) > .025 or abs(command[2]) > .1
    checks = {
        'survival_at_least_95pct': survival >= .95,
        # Per-episode errors avoid hiding left/right drift by averaging seeds.
        'velocity_error_below_0p04': all(np.linalg.norm(np.asarray(r['mean_velocity'])[:2]-np.asarray(command)[:2]) < .04 for r in records),
        'yaw_error_below_0p3': all(abs(r['mean_yaw_rate']-command[2]) < .3 for r in records),
        'valid_steps_each_foot': not moving or all(min(r['valid_steps']) >= max(2, int(seconds*.8)) for r in records),
        'alternation_at_least_80pct': not moving or all(r['alternation_fraction'] >= .8 for r in records),
        'clearance_at_least_5mm': not moving or all(min(r['foot_clearance_max_m']) >= .005 for r in records),
        'stance_slip_below_0p06': all(r['mean_stance_slip_m_s'] < .06 for r in records),
        'flight_fraction_below_10pct': all(r['flight_fraction'] < .1 for r in records),
    }
    return {'survival_rate': survival, 'mean_velocity': mean_v.tolist(),
            'checks': {k: bool(v) for k,v in checks.items()},
            'passed': bool(all(checks.values())), 'episodes': records}
