"""Figs. 2, 3 and 9: every lane's full state until its first episode ends (PROBE_OUT npz).

Records the raw observation vector (lander and adversary channels, including the realized
disturbance), both actions, done flags and rewards, with NaN once a lane's first episode
has ended. Takes the usual league.train arguments; set --eval-episodes to --total-agents.
"""
import os

import numpy as np

import league.runner as runner
import league.train as train

REC = dict(obs=[], act=[], done=[], rew=[])
alive = None
original = runner.DualPolicyRunner._step_environment


def step(self, actions):
    global alive
    obs = self.vector_observations.detach().cpu().numpy().copy()
    if alive is None:
        alive = np.ones(obs.shape[0], bool)
    original(self, actions)
    done = self.vector_dones.detach().cpu().numpy().copy()
    if alive.any():
        lanes = alive[:, None]
        acts = actions.detach().cpu().numpy()
        rewards = self.vector_rewards.detach().cpu().numpy()
        REC["obs"].append(np.where(lanes, obs, np.nan).astype(np.float32))
        REC["act"].append(np.where(lanes, acts, np.nan).astype(np.float32))
        REC["done"].append(np.where(alive, done, np.nan).astype(np.float32))
        REC["rew"].append(np.where(alive, rewards, np.nan).astype(np.float32))
        alive &= done < 0.5


runner.DualPolicyRunner._step_environment = step
try:
    train.main()
finally:
    out = os.environ["PROBE_OUT"]
    np.savez_compressed(out, **{k: np.stack(v) for k, v in REC.items()})
    print("saved", out, len(REC["obs"]), "steps")
