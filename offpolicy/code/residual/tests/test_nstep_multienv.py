"""[OURS] Multi-env n-step returns == the repo's single-env path.

Reference (repo): one TensorDictPrioritizedReplayBuffer(transform=MultiStepTransform(n, gamma)) per env, transitions
added one at a time with rb.add(td.unsqueeze(0)) exactly as train_residual_td3.py:182-199 / 400-410.
Ours: PerEnvNStep (learner_loop.py) = one transform per env, emitted transitions added to ONE shared buffer, with the envs'
transitions interleaved in time as they arrive from a vector env.
Also a negative control: a single shared transform with interleaved envs (what num_envs > 1 would do in the repo, hence
its assert at train_residual_td3.py:313) gives DIFFERENT, i.e. wrong, data.
"""
import os
import sys

import torch
from tensordict import TensorDict
from torchrl.data import LazyTensorStorage, TensorDictPrioritizedReplayBuffer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from learner_loop import PerEnvNStep  # noqa: E402
from resfit.rl_finetuning.utils.rb_transforms import MultiStepTransform  # noqa: E402

E, T, N_STEP, GAMMA = 4, 80, 3, 0.99
IGNORE = {"index", "_weight"}


def make_buffer(transform=None):
    return TensorDictPrioritizedReplayBuffer(storage=LazyTensorStorage(max_size=10_000, device="cpu"), alpha=0.0,
                                             beta=0.0, eps=1e-6, priority_key="_priority", transform=transform,
                                             batch_size=8)


def transition(e, t, done, reward):
    sid = torch.tensor([float(e * 1000 + t)])  # unique id carried in the state -> lets us match transitions
    return TensorDict({
        "obs": TensorDict({"observation.state": sid, "observation.base_action": torch.randn(7)}, batch_size=[]),
        "next": TensorDict({"obs": TensorDict({"observation.state": sid + 1, "observation.base_action": torch.randn(7)},
                                              batch_size=[]),
                            "done": torch.tensor(done), "reward": torch.tensor(reward, dtype=torch.float32)},
                           batch_size=[]),
        "action": torch.randn(7),
        "_priority": torch.tensor(10.0),
    }, batch_size=[]).unsqueeze(0)


def stream():
    g = torch.Generator().manual_seed(0)
    data = {}
    for e in range(E):
        dones = torch.rand(T, generator=g) < 0.08
        dones[-1] = False
        succ = torch.rand(T, generator=g) < 0.5
        data[e] = [transition(e, t, bool(dones[t]), float(dones[t] and succ[t])) for t in range(T)]
    return data


def contents(rb):
    td = rb[: len(rb)]
    order = td["obs", "observation.state"][:, 0].argsort()
    return td[order]


def assert_same(a, b):
    assert a.batch_size == b.batch_size, (a.batch_size, b.batch_size)
    keys_a = {k for k in a.keys(True, True) if (k if isinstance(k, str) else k[0]) not in IGNORE}
    keys_b = {k for k in b.keys(True, True) if (k if isinstance(k, str) else k[0]) not in IGNORE}
    assert keys_a == keys_b, keys_a ^ keys_b
    for k in keys_a:
        assert torch.equal(a[k], b[k]), k


def test_per_env_nstep_equals_repo_single_env_path():
    data = stream()
    ref_parts = []
    for e in range(E):  # repo path, one buffer per env
        rb = make_buffer(MultiStepTransform(n_steps=N_STEP, gamma=GAMMA))
        for td in data[e]:
            rb.add(td.clone())
        ref_parts.append(rb[: len(rb)])
    ref = torch.cat(ref_parts, 0)
    ref = ref[ref["obs", "observation.state"][:, 0].argsort()]

    shared, nstep = make_buffer(None), PerEnvNStep(E, N_STEP, GAMMA)  # ours, interleaved arrival
    for t in range(T):
        for e in range(E):
            out = nstep(e, data[e][t].clone())
            if out is not None:
                shared.add(out)
    ours = contents(shared)
    assert len(ours) == E * (T - N_STEP + 1), len(ours)  # the first n-1 of each stream are not emitted (as in the repo)
    assert_same(ref, ours)
    # sanity: n-step fields exist and mark terminals
    assert {"gamma", "nonterminal", "steps_to_next_obs"} <= set(ours.keys())
    assert (~ours["nonterminal"]).any() and ours["nonterminal"].any()


def test_shared_transform_with_interleaved_envs_is_wrong():
    data = stream()
    ref_parts = []
    for e in range(E):
        rb = make_buffer(MultiStepTransform(n_steps=N_STEP, gamma=GAMMA))
        for td in data[e]:
            rb.add(td.clone())
        ref_parts.append(rb[: len(rb)])
    ref = torch.cat(ref_parts, 0)
    ref = ref[ref["obs", "observation.state"][:, 0].argsort()]
    naive = make_buffer(MultiStepTransform(n_steps=N_STEP, gamma=GAMMA))
    for t in range(T):
        for e in range(E):
            naive.add(data[e][t].clone())
    bad = contents(naive)
    same_len = len(bad) == len(ref)
    if same_len:
        ids_next_ref = ref["next", "obs", "observation.state"]
        ids_next_bad = bad["next", "obs", "observation.state"]
        assert not torch.equal(ids_next_ref, ids_next_bad), "naive shared transform unexpectedly matched"
