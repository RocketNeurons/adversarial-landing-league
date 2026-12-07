"""MinGRU policy: the native weight layout, the explicit memory reset and the parallel scan
used by PPO."""
import numpy as np
import torch

from league.policy import MinGRUPolicy
from league.runner import DualPolicyRunner


def test_native_bf16_alignment_and_byte_exact_roundtrip(tmp_path):
    policy = MinGRUPolicy(18, 19, 64, 3, native_alignment=8)
    raw = np.arange(policy.expected_float_count(), dtype=np.float32)
    checkpoint = tmp_path / "native.bin"
    raw.tofile(checkpoint)

    policy.load_flat_bin(str(checkpoint))

    assert policy.encoder.weight.flatten()[0].item() == raw[0]
    assert policy.decoder.weight.flatten()[0].item() == raw[18 * 64]
    assert policy.logstd.flatten()[0].item() == raw[18 * 64 + 20 * 64]
    # logstd has 19 floats; the next bf16 tensor starts at an 8-float boundary.
    assert policy.mingru[0].weight.flatten()[0].item() == raw[2456]
    exported = policy.flat_native_parameters()
    assert exported.size == policy.native_storage_float_count()
    assert np.array_equal(raw, exported[: raw.size])
    assert np.count_nonzero(exported[raw.size :]) == 0

    full = np.arange(policy.native_storage_float_count(), dtype=np.float32)
    full_checkpoint = tmp_path / "native-full.bin"
    full.tofile(full_checkpoint)
    policy.load_flat_bin(str(full_checkpoint))
    assert np.array_equal(full, policy.flat_native_parameters())


def test_recurrent_reset_restores_explicit_native_zero_state():
    runner = object.__new__(DualPolicyRunner)
    runner.device = torch.device("cpu")
    runner.agents = 4
    runner.lander = MinGRUPolicy(5, 3, 8, 2, native_alignment=8)
    runner.adversary = None
    runner.lander_pool = None
    runner.opponent_pool = None
    runner.lander_state = torch.ones(2, 4, 8)
    runner.adversary_state = torch.ones(1)

    runner.reset_recurrent_states()

    assert runner.lander_state.shape == (2, 4, 8)
    assert torch.count_nonzero(runner.lander_state) == 0
    assert runner.adversary_state is None


def test_native_decoder_uses_action_rows_then_value_row():
    policy = MinGRUPolicy(2, 2, 2, 1, native_alignment=1)
    observation = torch.tensor([[0.3, -0.7]])
    state = policy.initial_state(1)

    with torch.no_grad():
        encoded = policy.encoder(observation)
        hidden, _ = policy._mingru_step(encoded, state)
        raw_decoder = policy.decoder(hidden)
        (mean, _), value, _ = policy.forward_eval(observation, state)

    assert torch.equal(mean, raw_decoder[:, :-1])
    assert torch.equal(value, raw_decoder[:, -1])


def test_native_sequence_training_honors_resets_and_has_gradients():
    policy = MinGRUPolicy(5, 3, 8, 2, native_alignment=8)
    observations = torch.randn(4, 6, 5)
    actions = torch.randn(4, 6, 3)
    resets = torch.zeros(4, 6, dtype=torch.bool)
    resets[1, 3] = True

    logprob, entropy, values, state = policy.evaluate_sequence(
        observations, actions, reset_before=resets
    )
    loss = -logprob.mean() - 0.01 * entropy.mean() + values.square().mean()
    loss.backward()

    assert logprob.shape == (4, 6)
    assert values.shape == (4, 6)
    assert state.shape == (2, 4, 8)
    assert all(parameter.grad is not None for parameter in policy.parameters())


def test_parallel_scan_sequence_matches_stepwise_reference():
    torch.manual_seed(3)
    policy = MinGRUPolicy(7, 4, 16, 3, native_alignment=4)
    for parameter in policy.parameters():
        torch.nn.init.normal_(parameter, std=0.3)
    observations = torch.randn(5, 37, 7)  # odd horizon exercises partial scan blocks
    actions = torch.randn(5, 37, 4)
    resets = torch.rand(5, 37) < 0.1
    resets[0, 0] = True
    initial = torch.rand(3, 5, 16)

    def run(method):
        policy.zero_grad(set_to_none=True)
        distribution, values, final = method(observations, initial, resets)
        logprob = distribution.log_prob(actions).sum(-1)
        loss = -logprob.mean() + values.square().mean() - 0.01 * distribution.entropy().mean()
        loss.backward()
        grads = torch.cat([p.grad.flatten() for p in policy.parameters()])
        return logprob.detach(), values.detach(), final.detach(), grads

    scan = run(policy.forward_sequence)
    reference = run(policy.forward_sequence_reference)
    for got, expected in zip(scan, reference):
        torch.testing.assert_close(got, expected, rtol=1e-5, atol=1e-5)
