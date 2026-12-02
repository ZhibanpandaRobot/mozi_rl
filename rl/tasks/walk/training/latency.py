"""Measured board transport delay with FIFO arrival and newest-command semantics."""

import torch
from mjlab.utils.buffers import DelayBuffer


class MeasuredLatencyBuffer(DelayBuffer):
    """Replay a chronological trace on a physics clock, with a random start per episode.

    Delay rounding is stochastic so a 12.5 ms measurement retains its mean on a
    5 ms clock. Commands cannot overtake one another or replace a newer command.
    """

    def __init__(self, trace_us, decimation, physics_dt_ms=5.0, ring_size=8, **kwargs):
        super().__init__(min_lag=0, **kwargs)
        if not trace_us or decimation < 1 or physics_dt_ms <= 0 or ring_size < 2:
            raise ValueError("Invalid measured-latency trace or clock")
        if min(trace_us) < 0 or max(trace_us) / 1000 / physics_dt_ms > self.max_lag:
            raise ValueError("Measured latency exceeds the delay history")
        self.trace_ms = torch.tensor(trace_us, device=self.device) / 1000.0
        self.decimation = decimation
        self.physics_dt_ms = physics_dt_ms
        self.ring_size = ring_size
        self.cursor = torch.zeros(self.batch_size, dtype=torch.long, device=self.device)
        self.issue = torch.full((self.batch_size, ring_size), -1, dtype=torch.long, device=self.device)
        self.arrive = torch.full_like(self.issue, 1 << 60)
        self.applied = torch.zeros(self.batch_size, dtype=torch.long, device=self.device)
        self.slot = 0
        self.calls = 0
        self.mean_ms_sum = 0.0
        self.mean_ms_count = 0
        self.held = None

    def randomize_start(self, env_ids):
        self.cursor[env_ids] = torch.randint(len(self.trace_ms), (len(env_ids),), device=self.device)
        self.issue[env_ids] = -1
        self.arrive[env_ids] = 1 << 60
        self.applied[env_ids] = self.calls

    def reset(self, batch_ids=None):
        super().reset(batch_ids)
        ids = slice(None) if batch_ids is None else batch_ids
        self.issue[ids] = -1
        self.arrive[ids] = 1 << 60
        self.applied[ids] = self.calls

    def append(self, data):
        tick = self.calls
        self.calls += 1
        if tick % self.decimation == 0:
            self.held = data
        super().append(self.held)
        if tick % self.decimation:
            return
        ms = self.trace_ms[self.cursor]
        self.cursor.add_(1).remainder_(len(self.trace_ms))
        steps = ms / self.physics_dt_ms
        lower = steps.floor()
        arrival = tick + (lower + (torch.rand_like(steps) < steps - lower).float()).long()
        previous = self.arrive[:, (self.slot - 1) % self.ring_size]
        self.issue[:, self.slot] = tick
        self.arrive[:, self.slot] = torch.where(previous < (1 << 59), torch.maximum(arrival, previous), arrival)
        self.slot = (self.slot + 1) % self.ring_size
        self.mean_ms_sum += float(ms.mean())
        self.mean_ms_count += 1

    def _sample_lags(self, mask):
        now = self.calls - 1
        arrived = self.arrive <= now
        newest = torch.where(arrived, self.issue, torch.full_like(self.issue, -1)).max(dim=1).values
        self.applied = torch.maximum(self.applied, newest)
        return (now - self.applied).clamp(0, self.max_lag)
