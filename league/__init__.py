"""Adversarial league training of a six-degree-of-freedom lunar lander.

The simulator is written in C (ocean/planetary_landing_6dof/) and compiled into
PufferLib's extension module `pufferlib._C`. Everything here is Python and
PyTorch. Modules, in the order data flows through them:

    config        read an experiment .ini into a dict, as PufferLib does
    layout        sizes of the shared observation and action vectors
    policy        the MinGRU network used by the lander and by every adversary
    checkpoints   load and save policies
    disturbances  random disturbance laws (structured laws, Ornstein-Uhlenbeck)
    opponents     pools of frozen opponents that share one vectorized rollout
    runner        steps the simulator with both policies and collects rollouts
    ppo           generalized advantage estimation and the PPO update
    evaluation    the lane-quota evaluation protocol
    train         command line: train or evaluate one role in one process

    jobs          shared helpers of the campaign controller (subprocesses, json)
    foundation    warm-up stages: stochastic lander pi_S, first adversary alpha_0
    league        league rounds, promotion gate, prioritized rehearsal, audits

docs/GUIDE.md walks through all of it.
"""
