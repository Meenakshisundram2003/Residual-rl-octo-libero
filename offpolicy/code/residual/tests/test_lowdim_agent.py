"""[OURS] Invariants of the ported low-dim residual agent (resfit_port q_agent/actor/critic + learner_loop).

- shapes of actor / 10-head critic in low-dim mode; no encoder parameters / optimizer
- zero-initialised last actor layer (actor_last_layer_init_scale=0.0, residual_td3.py:98) => residual exactly 0
- residual mask: the gripper residual is exactly 0 even with exploration noise
- a full agent.update (critic + actor) on n-step batches from the real buffer path gives finite losses and changes weights
- ActionScaler round trip with a_res = 0 returns the base action (torch 2.x)
- make_config: repo quirk (stale stddev_schedule after overriding stddev_max) and our fix
"""
import os
import sys

import pytest
import torch
from omegaconf import OmegaConf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from learner_loop import Learner, make_config  # noqa: E402
from resfit.rl_finetuning.config.residual_td3 import ResidualTD3DexmgConfig  # noqa: E402
from resfit.rl_finetuning.off_policy.common_utils import utils  # noqa: E402
from resfit.rl_finetuning.utils.normalization import ActionScaler, StateStandardizer  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
MASK = [1, 1, 1, 1, 1, 1, 0]
S, A, B = 119, 7, 32


def learner(overrides=()):
    cfg = make_config(["algo.offline_fraction=0.0", f"agent.device={DEV}", "algo.prefetch_batches=0", *overrides])
    lr = Learner(cfg, state_dim=S, action_dim=A, num_envs=2, residual_mask=MASK, device=DEV)
    lr.standardizer = StateStandardizer(torch.zeros(S - 10), torch.ones(S - 10), device=DEV)
    return lr


def fake_obs(n=B):
    return {"observation.state": torch.randn(n, S, device=DEV),
            "observation.base_action": torch.rand(n, A, device=DEV) * 2 - 1}


def test_shapes_zero_init_and_mask():
    ag = learner().agent
    assert ag.lowdim and len(list(ag.encoders.parameters())) == 0 and ag.encoder_opt is None
    obs = fake_obs()
    with torch.no_grad(), utils.eval_mode(ag):
        a_det = ag.act(dict(obs), eval_mode=True, stddev=0.0, cpu=False)
        a_noisy = ag.act(dict(obs), eval_mode=False, stddev=0.05, cpu=False)
    assert a_det.shape == (B, A)
    assert torch.count_nonzero(a_det) == 0, "zero-init last layer must give an exactly-zero residual"
    assert torch.count_nonzero(a_noisy[:, 6]) == 0, "masked gripper dim must stay exactly 0"
    assert torch.count_nonzero(a_noisy[:, :6]) > 0
    feat = ag._encode(obs, augment=False)
    q_all = ag.critic(feat, obs["observation.state"], obs["observation.base_action"])
    assert q_all.shape == (ag.cfg.critic.num_q, B, 1) == (10, B, 1)
    assert ag.critic.q_value(feat, obs["observation.state"], obs["observation.base_action"]).shape == (B, 1)
    # actor input = state + base action (actor.py:76-78), critic heads input = state + action
    assert ag.actor.policy[0].in_features == S + A
    assert ag.critic.q_ensemble._head_template.net[0].in_features == S + A


def test_update_changes_weights_and_is_finite():
    lr = learner()
    ag = lr.agent
    for t in range(300):  # feed the real buffer path (per-env n-step) with fake transitions
        obs, nxt = fake_obs(2), fake_obs(2)
        done = torch.tensor([t % 37 == 36, t % 53 == 52])
        lr.add_transitions(obs, nxt, torch.rand(2, A) * 2 - 1, done.float(), done)
    assert len(lr.rb) == 2 * (300 - lr.cfg.algo.n_step + 1)
    last = [m for m in ag.actor.policy.modules() if isinstance(m, torch.nn.Linear)][-1]
    w_actor0, w_critic0 = last.weight.detach().clone(), next(ag.critic.parameters()).detach().clone()
    for i in range(8):
        batch = lr.rb.sample(lr.online_batch_size).to(DEV)
        m = ag.update(batch, stddev=0.05, update_actor=(i + 1) % 4 == 0, bc_batch=None, ref_agent=ag)
        assert all(torch.isfinite(torch.as_tensor(v)).all() for k, v in m.items() if not k.startswith("_"))
    assert "train/actor_loss_base" in m
    assert not torch.equal(last.weight.detach(), w_actor0), "actor last layer did not change"
    assert not torch.equal(next(ag.critic.parameters()).detach(), w_critic0), "critic did not change"


def test_action_scaler_zero_residual_roundtrip():
    sc = ActionScaler(torch.tensor([-0.9375] * 3 + [-0.1875, -0.3675, -0.36, -1.0]),
                      torch.tensor([0.9375] * 3 + [0.1971, 0.3364, 0.375, 1.0]), action_scale=0.1)
    a = torch.tensor([[0.3, -0.5, 0.9, 0.05, -0.2, 0.1, -1.0]])
    assert torch.allclose(sc.unscale(sc.scale(a) + 0.0), a, atol=1e-6)


def test_config_stddev_quirk_and_fix():
    raw = OmegaConf.merge(OmegaConf.structured(ResidualTD3DexmgConfig), OmegaConf.from_dotlist(["algo.stddev_max=0.025",
                                                                                                  "algo.stddev_min=0.025"]))
    # repo behaviour (hydra-style override of a structured config): schedule string stays at the default 0.05
    assert raw.algo.stddev_schedule == "linear(0.05,0.05,300000)"
    fixed = make_config(["algo.stddev_max=0.025", "algo.stddev_min=0.025"])
    assert fixed.algo.stddev_schedule == "linear(0.025,0.025,300000)"
    assert utils.schedule(fixed.algo.stddev_schedule, 1000) == pytest.approx(0.025)
    d = make_config()  # chosen preset = repo defaults (Can/Square)
    assert (d.algo.n_step, d.algo.gamma, d.agent.actor.action_scale, d.agent.actor_lr, d.algo.num_updates_per_iteration,
            d.agent.critic.num_q) == (3, 0.99, 0.1, 1e-6, 4, 10)
