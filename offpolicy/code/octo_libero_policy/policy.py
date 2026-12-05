"""Frozen Octo policy for LIBERO: (third-person image, language) -> action chunk in LIBERO's action convention.

Runs in the octo env. Usable directly (e.g. as the frozen base policy for residual RL) or behind eval/policy_server.py.

Conventions (see SETUP_LOG.md, Steps 5-6):
  * Input image: 256x256x3 uint8 in the TRAINING (RLDS) orientation. The LIBERO client converts the raw robosuite
    render (upside-down) before sending.
  * Model output: (action_horizon, 7) = 6 EEF deltas (un-normalized with the dataset statistics) + gripper in Octo's
    convention (1 = open, 0 = closed, not normalized).
  * Returned "env" actions: same 6 deltas, gripper mapped to LIBERO/robosuite (-1 = open, +1 = close) by thresholding
    at 0.5.
"""
import json
from collections import deque
from typing import Optional

import jax
import numpy as np

from octo.model.octo_model import OctoModel


def octo_gripper_to_env(gripper: np.ndarray) -> np.ndarray:
    """Octo absolute gripper (1 open, 0 closed) -> LIBERO command (-1 open, +1 close)."""
    return np.where(gripper > 0.5, -1.0, 1.0)


class OctoLiberoPolicy:
    def __init__(self, checkpoint_dir: str, step: Optional[int] = None, unnorm_stats_json: Optional[str] = None,
                 window_size: Optional[int] = None, seed: int = 0):
        self.checkpoint_dir, self.step = checkpoint_dir, step
        self.model = OctoModel.load_pretrained(checkpoint_dir, step=step)
        if unnorm_stats_json is not None:
            stats = json.load(open(unnorm_stats_json))["action"]
        else:
            stats = self.model.dataset_statistics["action"]
        self.action_stats = {k: np.asarray(v) for k, v in stats.items()}
        example_obs = self.model.example_batch["observation"]
        # Trained window = example batch's history length (as in octo_model.py:470). Do NOT use config["window_size"]:
        # finetune.py saves the pretrained config (window 2) even when fine-tuning with window_size=1.
        self.window_size = int(window_size or example_obs["timestep_pad_mask"].shape[1])
        self.obs_keys = set(example_obs.keys())
        self.pad_keys = set(example_obs.get("pad_mask_dict", {}).keys())
        self.wrist_shape = tuple(example_obs["image_wrist"].shape[-3:]) if "image_wrist" in example_obs else None
        self.action_horizon = int(self.model.example_batch["action"].shape[-2])
        self.rng = jax.random.PRNGKey(seed)
        self._task_cache = {}
        self.reset()

    def info(self) -> dict:
        return dict(checkpoint_dir=self.checkpoint_dir, step=self.step, window_size=self.window_size,
                    action_horizon=self.action_horizon, obs_keys=sorted(self.obs_keys),
                    action_stats={k: np.asarray(v).tolist() for k, v in self.action_stats.items()})

    def reset(self):
        """Call at the start of every episode: clears the observation history."""
        self.history = deque(maxlen=self.window_size)
        self.t = 0

    def _task(self, instruction: str):
        if instruction not in self._task_cache:
            self._task_cache[instruction] = self.model.create_tasks(texts=[instruction])
        return self._task_cache[instruction]

    def _observation(self) -> dict:
        n_real = len(self.history)
        frames = [self.history[0]] * (self.window_size - n_real) + list(self.history)  # front-pad with oldest frame
        mask = np.array([False] * (self.window_size - n_real) + [True] * n_real)[None]
        obs = {"image_primary": np.stack(frames)[None], "timestep_pad_mask": mask}
        if "timestep" in self.obs_keys:
            ts = np.arange(self.t - self.window_size + 1, self.t + 1).clip(min=0).astype(np.int32)
            obs["timestep"] = ts[None]
        if self.wrist_shape is not None:  # trained with wrist=None -> zero image, pad mask False (as in training)
            obs["image_wrist"] = np.zeros((1, self.window_size) + self.wrist_shape, dtype=np.uint8)
        pad = {"image_primary": mask, "image_wrist": np.zeros_like(mask), "timestep": mask}
        obs["pad_mask_dict"] = {k: v for k, v in pad.items() if k in self.pad_keys}
        return obs

    def __call__(self, image: np.ndarray, instruction: str) -> dict:
        """image: (256, 256, 3) uint8 in training orientation. Returns {"raw": (H,7) Octo convention, "env": (H,7) LIBERO}."""
        assert image.dtype == np.uint8 and image.ndim == 3, (image.dtype, image.shape)
        self.history.append(image)
        self.rng, key = jax.random.split(self.rng)
        actions = self.model.sample_actions(self._observation(), self._task(instruction),
                                            unnormalization_statistics=self.action_stats, rng=key)
        raw = np.asarray(actions[0], dtype=np.float64)
        env = raw.copy()
        env[:, 6] = octo_gripper_to_env(raw[:, 6])
        self.t += 1
        return {"raw": raw, "env": env}
