"""results.json in the SAME format as eval/libero_client.py (baseline), plus a "residual" block.  [OURS]

Baseline format (libero_client.py:74-79, 118-138):
  top level: task_suite, seed, checkpoint_dir, checkpoint_step, window_size, action_horizon, exec_horizon,
             num_trials_per_task, max_steps, num_settle_steps, resolution, image_transform, started, finished,
             overall_success_rate, overall_successes, overall_trials, wall_time_s, tasks
  tasks[str(task_id)] = {language, successes, trials, success_rate, episodes: [{trial, success, steps}]}
  where trial = init-state index (as in the baseline). Our files evaluate only some scenes, so "trial" values are the
  scene indices actually run, and num_trials_per_task = number of episodes run per task.
Python 3.8 compatible (imported by the libero-env workers).
"""
import datetime
import json


def make_results(*, task_suite, seed, server_info, task_id, language, episodes, max_steps, num_settle_steps,
                 resolution=256, image_transform="rot180", started=None, wall_time_s=None, extra=None):
    episodes = sorted(episodes, key=lambda e: e["trial"])
    n_succ = int(sum(bool(e["success"]) for e in episodes))
    n = len(episodes)
    r = dict(
        task_suite=task_suite, seed=seed, checkpoint_dir=server_info.get("checkpoint_dir"),
        checkpoint_step=server_info.get("step"), window_size=server_info.get("window_size"),
        action_horizon=server_info.get("action_horizon"), exec_horizon=server_info.get("action_horizon"),
        num_trials_per_task=n, max_steps=max_steps, num_settle_steps=num_settle_steps, resolution=resolution,
        image_transform=image_transform, started=started or datetime.datetime.now().isoformat(),
        tasks={str(task_id): dict(language=language, successes=n_succ, trials=n, success_rate=n_succ / max(n, 1),
                                  episodes=[dict(trial=int(e["trial"]), success=bool(e["success"]),
                                                 steps=int(e["steps"])) for e in episodes])},
        overall_success_rate=n_succ / max(n, 1), overall_successes=n_succ, overall_trials=n,
        finished=datetime.datetime.now().isoformat(),
    )
    if wall_time_s is not None:
        r["wall_time_s"] = wall_time_s
    if extra:
        r.update(extra)
    return r


def merge_results(parts):
    """Merge several results dicts for the same task/seed (e.g. one per worker) into one."""
    base = json.loads(json.dumps(parts[0]))
    (task_id,) = base["tasks"].keys()
    eps = [e for p in parts for e in p["tasks"][task_id]["episodes"]]
    trials = [e["trial"] for e in eps]
    assert len(set(trials)) == len(trials), "duplicate scenes across parts"
    starts = sorted(p["started"] for p in parts)
    walls = [p.get("wall_time_s") for p in parts if p.get("wall_time_s") is not None]
    extra = {k: v for k, v in base.items() if k not in (
        "task_suite", "seed", "checkpoint_dir", "checkpoint_step", "window_size", "action_horizon", "exec_horizon",
        "num_trials_per_task", "max_steps", "num_settle_steps", "resolution", "image_transform", "started", "finished",
        "tasks", "overall_success_rate", "overall_successes", "overall_trials", "wall_time_s")}
    info = dict(checkpoint_dir=base["checkpoint_dir"], step=base["checkpoint_step"], window_size=base["window_size"],
                action_horizon=base["action_horizon"])
    return make_results(task_suite=base["task_suite"], seed=base["seed"], server_info=info, task_id=task_id,
                        language=base["tasks"][task_id]["language"], episodes=eps, max_steps=base["max_steps"],
                        num_settle_steps=base["num_settle_steps"], resolution=base["resolution"],
                        image_transform=base["image_transform"], started=starts[0],
                        wall_time_s=max(walls) if walls else None, extra=extra)
