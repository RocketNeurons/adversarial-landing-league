"""Random disturbances: the 'structured random' condition and the Ornstein-Uhlenbeck process.

A random disturbance source produces the same 25 commands in [-1, 1] as a
learned adversary (layout.py), so random and learned disturbances go through
the same severity scaling, filters, rate limits and outage rule inside the
simulator and are directly comparable.

StructuredDisturbance draws, per episode and per channel group, one law that
mimics a physical disturbance (paper Sec. II.C):
    force, torque   drift (persistent load whose direction wanders, like a
                    crosswind), gust (1-cos pulses at random times) or sine
                    (1-3 slow sinusoids along a fixed axis), optionally only
                    below a random altitude
    thrust loss     a step or a ramp to a random level at a random time
    misalignment    a constant pair of angles from a random time
    RCS outages     one to four random thrusters fail at random times
OrnsteinUhlenbeck moves every channel at once with a correlated random signal.
It is used in a quarter of the disturbed episodes of stochastic training only.
Every random number comes from torch's global generator, seeded per job.
"""
from __future__ import annotations

import math

import torch

from league.layout import RCS_UNITS


class StructuredDisturbance:
    """Structured random disturbance laws for every environment of a vector.

    Each channel group (force, torque, thrust, misalignment, rcs) is active in
    an episode with probability `group_probability`, at least one per episode.
    """

    VECTOR_LAWS = ("drift", "gust", "sine")

    def __init__(self, agents: int, device: torch.device, channels: int, dt: float = 0.1,
                 pos_scale: float = 3000.0, group_probability: float = 0.7,
                 late_onset_probability: float = 0.3):
        self.agents, self.device, self.dt = agents, device, float(dt)
        self.channels = channels
        self.pos_scale = float(pos_scale)
        self.group_probability = float(group_probability)
        self.late_onset_probability = float(late_onset_probability)
        A = agents
        z = lambda *shape: torch.zeros(*shape, device=device)  # noqa: E731
        self.t = z(A)
        # groups: force, torque, thrust, misalignment, rcs
        self.active = torch.zeros(A, 5, dtype=torch.bool, device=device)
        self.law = torch.zeros(A, 2, dtype=torch.long, device=device)  # law of force, torque
        self.onset_alt = z(A, 2)  # inf = no late onset
        self.direction = z(A, 2, 3)
        self.turn_rate = z(A, 2)
        self.mag_mean = z(A, 2)
        self.mag_tau = z(A, 2)
        self.mag = z(A, 2)
        self.gust_wait = z(A, 2)
        self.gust_age = z(A, 2)
        self.gust_len = z(A, 2)
        self.gust_peak = z(A, 2)
        self.gust_mean_wait = z(A, 2)
        self.gust_dir = z(A, 2, 3)
        self.sine_axis = z(A, 2, 3)
        self.sine_amp = z(A, 2, 3)
        self.sine_period = z(A, 2, 3)
        self.sine_phase = z(A, 2, 3)
        self.thrust_onset = z(A)
        self.thrust_ramp = z(A)
        self.thrust_level = z(A)
        self.misalign_onset = z(A)
        self.misalign_target = z(A, 2)
        self.rcs_fail_time = z(A, RCS_UNITS)  # inf = never fails
        self.reset(torch.ones(A, dtype=torch.bool, device=device))

    def _uniform(self, n, *shape, low=0.0, high=1.0):
        return low + (high - low) * torch.rand(n, *shape, device=self.device)

    def _unit(self, n, *shape):
        v = torch.randn(n, *shape, 3, device=self.device)
        return v / v.norm(dim=-1, keepdim=True).clamp_min(1e-6)

    def reset(self, lanes: torch.Tensor) -> None:
        """Draw new laws and parameters for the environments in `lanes` (a bool mask)."""
        idx = lanes.nonzero(as_tuple=True)[0]
        n = int(idx.numel())
        if n == 0:
            return
        u = self._uniform
        self.t[idx] = 0.0
        active = torch.rand(n, 5, device=self.device) < self.group_probability
        none = ~active.any(dim=1)
        if none.any():
            pick = torch.randint(0, 5, (int(none.sum()),), device=self.device)
            active[none.nonzero(as_tuple=True)[0], pick] = True
        self.active[idx] = active
        self.law[idx] = torch.randint(0, len(self.VECTOR_LAWS), (n, 2), device=self.device)
        late = torch.rand(n, 2, device=self.device) < self.late_onset_probability
        self.onset_alt[idx] = torch.where(late, u(n, 2, low=20.0, high=300.0),
                                          torch.full((n, 2), float("inf"), device=self.device))
        # drift: direction random-walks on the sphere, magnitude relaxes to a random mean
        self.direction[idx] = self._unit(n, 2)
        self.turn_rate[idx] = u(n, 2, high=math.radians(15.0))
        self.mag_mean[idx] = u(n, 2, low=0.4, high=1.0)
        self.mag_tau[idx] = u(n, 2, low=5.0, high=30.0)
        self.mag[idx] = self.mag_mean[idx]
        # gust: exponential waits between 1-cos pulses
        self.gust_mean_wait[idx] = u(n, 2, low=8.0, high=30.0)
        self.gust_wait[idx] = -self.gust_mean_wait[idx] * torch.log(u(n, 2).clamp_min(1e-6))
        self.gust_age[idx] = 0.0
        self.gust_len[idx] = 0.0
        self.gust_peak[idx] = 0.0
        # sine: one to three sinusoids along a fixed random axis
        self.sine_axis[idx] = self._unit(n, 2)
        count = torch.randint(1, 4, (n, 2, 1), device=self.device)
        amp = u(n, 2, 3) * (torch.arange(3, device=self.device) < count)
        total = amp.sum(-1, keepdim=True).clamp_min(1e-6)
        self.sine_amp[idx] = amp / total * u(n, 2, 1, low=0.5, high=1.0)
        self.sine_period[idx] = torch.exp(u(n, 2, 3, low=math.log(2.0), high=math.log(50.0)))
        self.sine_phase[idx] = u(n, 2, 3, high=2 * math.pi)
        # thrust loss: a step (probability 0.5) or a ramp to a random level
        self.thrust_onset[idx] = u(n, high=40.0)
        step = torch.rand(n, device=self.device) < 0.5
        self.thrust_ramp[idx] = torch.where(step, torch.zeros(n, device=self.device),
                                            u(n, low=2.0, high=20.0))
        self.thrust_level[idx] = u(n, low=0.3, high=1.0)
        # misalignment: a constant target from a random time
        self.misalign_onset[idx] = u(n, high=40.0)
        self.misalign_target[idx] = u(n, 2, low=-1.0, high=1.0)
        # RCS: one to four random units fail at random times
        failures = torch.randint(1, 5, (n, 1), device=self.device)
        rank = torch.rand(n, RCS_UNITS, device=self.device).argsort(dim=1).argsort(dim=1)
        times = u(n, RCS_UNITS, high=60.0)
        never = torch.full_like(times, float("inf"))
        self.rcs_fail_time[idx] = torch.where(rank < failures, times, never)

    def _vector(self, g: int, altitude: torch.Tensor) -> torch.Tensor:
        """Unit-ball command of vector group g (0 force, 1 torque) for this step."""
        dt = self.dt
        law = self.law[:, g]
        # drift: random walk of the direction on the sphere, Ornstein-Uhlenbeck magnitude
        direction = self.direction[:, g]
        step = (torch.randn(self.agents, 3, device=self.device)
                * (self.turn_rate[:, g:g + 1] * math.sqrt(dt)))
        d = direction + step - (step * direction).sum(-1, keepdim=True) * direction
        self.direction[:, g] = d / d.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        rho = torch.exp(-dt / self.mag_tau[:, g])
        noise = torch.randn(self.agents, device=self.device) * torch.sqrt(1 - rho * rho) * 0.15
        mean = self.mag_mean[:, g]
        self.mag[:, g] = (mean + rho * (self.mag[:, g] - mean) + noise).clamp(0.0, 1.0)
        drift = self.mag[:, g:g + 1] * self.direction[:, g]
        # gust: wait -> 1-cos pulse -> wait
        self.gust_wait[:, g] -= dt
        start = (self.gust_wait[:, g] <= 0) & (self.gust_len[:, g] == 0)
        if start.any():
            k = int(start.sum())
            self.gust_len[start, g] = self._uniform(k, low=2.0, high=10.0)
            self.gust_peak[start, g] = self._uniform(k, low=0.5, high=1.0)
            self.gust_age[start, g] = 0.0
            self.gust_dir[start, g] = self._unit(k)
        in_gust = self.gust_len[:, g] > 0
        angle = 2 * math.pi * self.gust_age[:, g] / self.gust_len[:, g].clamp_min(1e-6)
        shape = 0.5 * (1 - torch.cos(angle))
        gust = (self.gust_peak[:, g] * shape * in_gust).unsqueeze(-1) * self.gust_dir[:, g]
        self.gust_age[:, g] += dt * in_gust
        ended = in_gust & (self.gust_age[:, g] >= self.gust_len[:, g])
        if ended.any():
            self.gust_len[ended, g] = 0.0
            self.gust_wait[ended, g] = -self.gust_mean_wait[ended, g] * torch.log(
                self._uniform(int(ended.sum())).clamp_min(1e-6))
        # sine: sum of slow sinusoids along a fixed axis
        wave = (self.sine_amp[:, g] * torch.sin(
            2 * math.pi * self.t[:, None] / self.sine_period[:, g] + self.sine_phase[:, g])).sum(-1)
        sine = wave.unsqueeze(-1) * self.sine_axis[:, g]
        out = torch.where((law == 0)[:, None], drift,
                          torch.where((law == 1)[:, None], gust, sine))
        late_ok = altitude <= self.onset_alt[:, g]
        return out * late_ok[:, None]

    def act(self, observations: torch.Tensor, pending_done: torch.Tensor) -> torch.Tensor:
        """Commands for this step; environments whose episode just ended draw new laws."""
        reset = pending_done.bool()
        if reset.any():
            self.reset(reset)
        altitude = observations[:, 2].clamp(-1.0, 1.0) * self.pos_scale
        out = torch.zeros(self.agents, self.channels, device=self.device)
        out[:, 0:3] = self._vector(0, altitude) * self.active[:, 0:1]
        out[:, 3:6] = self._vector(1, altitude) * self.active[:, 1:2]
        ramp = ((self.t - self.thrust_onset) / self.thrust_ramp.clamp_min(1e-6)).clamp(0.0, 1.0)
        ramp = torch.where(self.thrust_ramp > 0, ramp, (self.t >= self.thrust_onset).float())
        out[:, 6] = self.thrust_level * ramp * self.active[:, 2]
        on = (self.t >= self.misalign_onset).float()[:, None]
        out[:, 7:9] = self.misalign_target * on * self.active[:, 3:4]
        if self.channels >= 9 + RCS_UNITS:
            failed = (self.t[:, None] >= self.rcs_fail_time).float()
            out[:, 9:9 + RCS_UNITS] = failed * self.active[:, 4:5]
        self.t += self.dt
        return out.clamp(-1.0, 1.0)


class OrnsteinUhlenbeck:
    """x_{k+1} = clip(rho x_k + sigma sqrt(1 - rho^2) eps_k, -1, 1) on every channel.

    With rho = 0.985 at 0.1 s steps the correlation time is about 7 s.
    """

    def __init__(self, agents: int, channels: int, rho: float, sigma: float,
                 device: torch.device):
        assert 0.0 <= rho < 1.0 and sigma > 0.0, (rho, sigma)
        self.rho, self.sigma = rho, sigma
        self.state = torch.zeros(agents, channels, device=device, dtype=torch.float32)

    def reset(self, lanes: torch.Tensor) -> None:
        self.state[lanes] = 0.0

    def step(self) -> torch.Tensor:
        innovation = math.sqrt(max(1.0 - self.rho * self.rho, 1e-8))
        noise = torch.randn_like(self.state)
        self.state.mul_(self.rho).add_(noise, alpha=innovation * self.sigma).clamp_(-1.0, 1.0)
        return self.state
