"""[OURS, FX] Checks for the task-4 fixture-state variant (residual_env_fx.py). Needs a running Octo server.
Run in the LIBERO env (activated):  OCTO_LIBERO_AUTHKEY=<key> python tests/check_fixture_state_fx.py --octo_port P

1. obs dimension: state 113 (+ task one-hot 10) = 123 with --fixture_state, as the learner will see it.
2. the appended values equal a direct read of the sim (top-drawer slide qpos, cabinet base xyz).
3. across the 50 init states the slide position and cabinet x, y vary; cabinet z is reported (it sits on the table).
4. the values are read live: after some motion steps they still equal the sim.
5. fixture_state off ==> (a) the observation code path is bit-identical to the original residual_env.py on the SAME
   raw observation; (b) separate env instances agree within 1e-6. (Two instances of the ORIGINAL class already differ by
   up to ~1e-19 in a few values in one process, so instance-to-instance bit identity is not expected; found 2026-11-22.)
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import residual_env as base  # noqa: E402
import residual_env_fx as fx  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--octo_port", type=int, required=True)
    p.add_argument("--task_id", type=int, default=4)
    a = p.parse_args()

    env = fx.ResidualLiberoEnv(a.task_id, a.octo_port, fixture_state=True)
    d = env.obs_dims
    print(f"[1] obs_dims {d}: state {d['state']} + task_onehot {d['task_onehot']} = {d['state'] + d['task_onehot']}")
    assert d["state"] == 113 and d["state"] + d["task_onehot"] == 123

    vals = []
    for k in range(len(env.init_states)):
        obs = env.reset(k)
        assert obs["state"].shape == (113,), obs["state"].shape
        f = obs["state"][109:].astype(np.float64)
        assert np.allclose(f, fx.fixture_state(env.env.env.sim), atol=1e-6), (f, fx.fixture_state(env.env.env.sim))
        vals.append(f)
    vals = np.array(vals)
    names = ["top_drawer_slide", "cabinet_x", "cabinet_y", "cabinet_z"]
    print(f"[2] appended values == direct sim read for all {len(vals)} init states")
    for n, col in zip(names, vals.T):
        print(f"[3] {n:16s} min {col.min():+.4f} max {col.max():+.4f} std {col.std():.4f} "
              f"{'VARIES' if col.std() > 1e-4 else 'CONSTANT'}")
    assert vals[:, 0].std() > 1e-4 and vals[:, 1].std() > 1e-4 and vals[:, 2].std() > 1e-4

    obs = env.reset(0)
    for _ in range(12):
        obs, *_ = env.step(np.zeros(7, np.float32))
    assert np.allclose(obs["state"][109:], fx.fixture_state(env.env.env.sim), atol=1e-6)
    print("[4] after 12 policy steps the appended values still equal the live sim state")
    env.close()

    off = fx.ResidualLiberoEnv(a.task_id, a.octo_port, fixture_state=False)
    ref = base.ResidualLiberoEnv(a.task_id, a.octo_port)
    ref2 = base.ResidualLiberoEnv(a.task_id, a.octo_port)
    assert off.obs_dims["state"] == 109
    for k in (0, 7, 21, 49):
        s_off, s_ref, s_ref2 = off.reset(k)["state"], ref.reset(k)["state"], ref2.reset(k)["state"]
        raw, ba = off.last_raw_obs, off.chunk[off.k]
        m_fx, m_base = fx.ResidualLiberoEnv._make_obs(off, raw, ba), base.ResidualLiberoEnv._make_obs(off, raw, ba)
        assert all(np.array_equal(m_fx[key], m_base[key]) for key in m_base), k  # (a) exact, same input
        assert s_off.shape == s_ref.shape == (109,) and np.allclose(s_off, s_ref, atol=1e-6), k  # (b)
        print(f"[5] init {k}: same-input code path bit-identical; fx-off vs original max|diff| "
              f"{np.abs(s_off - s_ref).max():.1e}; control original vs original {np.abs(s_ref2 - s_ref).max():.1e}")
    off.close()
    ref.close()
    ref2.close()
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
