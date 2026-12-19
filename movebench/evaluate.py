"""Evaluate a policy on MoveBench, bare or wrapped with PPC.

Example::

    python -m movebench.evaluate --policy gr00t --checkpoint /path/to/checkpoint \
        --method ppc --tasks dynamic --output results/gr00t_ppc.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional

import numpy as np

from ppc import PPCConfig, PPCController
from ppc.correction import retime_chunk

from . import observation as O
from .motion import SimulatorMotion
from .tasks import MAX_EPISODE_STEPS, NUM_EPISODES, TASKS, make_env, resolve_tasks
from .wrappers import VelocityConsistentPose


def step_env(env, action: np.ndarray):
    """Send a 7-D action (six arm deltas and one gripper command) to the robot."""
    gripper = np.full(6, float(action[6]), dtype=np.float32)
    return env.step(np.concatenate([action[:6], gripper]))


def is_success(env) -> bool:
    return bool(O.to_numpy(env.unwrapped.evaluate().get("success", False)).item())


def run_episode(env, policy, seed: int, *, controller: Optional[PPCController] = None,
                motion: Optional[SimulatorMotion] = None, exec_horizon: int = 10,
                max_steps: int = MAX_EPISODE_STEPS) -> dict:
    """Roll out one episode.

    With ``controller=None`` the policy runs bare: the first ``exec_horizon``
    actions of every chunk are executed open loop.  With a controller every
    chunk is corrected by PPC, which also decides when the policy is queried
    again.
    """
    obs, _ = env.reset(seed=seed)
    object_name = getattr(env.unwrapped, "current_object_name", None) or "object"
    instruction = f"Pick up the {object_name}."
    policy.reset()
    if controller is not None:
        controller.reset(O.tcp_pose(obs)[:3])
        motion.reset(obs)

    actions = np.zeros((0, 7), dtype=np.float32)
    chunk_start, next_inference = 0, 0
    alphas = []
    min_distance, success = float("inf"), False

    for step in range(max_steps):
        if step >= next_inference:
            chunk = policy.infer(obs, instruction)
            if controller is None:
                actions = retime_chunk(chunk, 1.0, np.zeros((exec_horizon, 3), dtype=np.float32),
                                       action_scale=1.0)
                alphas.append(1.0)
            else:
                signal = motion.estimate(obs)
                actions, correction = controller.correct(chunk, signal)
                alphas.append(float(correction.alpha))
            chunk_start, next_inference = step, step + len(actions)

        action = actions[step - chunk_start]
        obs, _, terminated, truncated, _ = step_env(env, action)

        gripper, target = O.tcp_pose(obs)[:3], O.object_pose(obs)[:3]
        if controller is not None:
            controller.observe(gripper, O.object_velocity(obs), target)
            motion.observe(obs)
        min_distance = min(min_distance, float(np.linalg.norm(gripper - target)))

        if is_success(env):
            success = True
            break
        if terminated or truncated:
            break

    return {
        "seed": int(seed),
        "success": bool(success),
        "object": object_name,
        "steps": int(step + 1),
        "min_distance_mm": 1000.0 * min_distance,
        "mean_alpha": float(np.mean(alphas)) if alphas else 1.0,
    }


def evaluate(policy, tasks: list[str], *, method: str = "ppc",
             config: Optional[PPCConfig] = None, velocity_consistent_pose: bool = False,
             num_episodes: int = NUM_EPISODES, seed: int = 0, verbose: bool = True) -> dict:
    """Evaluate ``policy`` on a list of MoveBench tasks.

    Args:
        policy: object with ``reset()`` and ``infer(obs, instruction) -> (T, 7)``.
        tasks: task names, see :data:`movebench.tasks.TASKS`.
        method: ``"ppc"`` or ``"bare"``.
        config: PPC constants.  ``chunk_length`` must match the chunk of the policy.
        velocity_consistent_pose: wrap the environment with
            :class:`movebench.wrappers.VelocityConsistentPose`.
        num_episodes: episodes per task, with seeds ``seed .. seed + num_episodes - 1``.
    """
    if method not in ("ppc", "bare"):
        raise ValueError(f"method must be 'ppc' or 'bare', got {method!r}")
    config = config or PPCConfig()
    controller = PPCController(config) if method == "ppc" else None
    motion = SimulatorMotion() if method == "ppc" else None

    results = {}
    for task in tasks:
        env = make_env(task)
        if velocity_consistent_pose:
            env = VelocityConsistentPose(env)
        episodes = []
        for index in range(num_episodes):
            episode = run_episode(env, policy, seed + index, controller=controller,
                                  motion=motion, exec_horizon=config.exec_horizon)
            episodes.append(episode)
            if verbose:
                print(f"  [{task}] episode {index:3d}  success={episode['success']}  "
                      f"steps={episode['steps']}  alpha={episode['mean_alpha']:.2f}", flush=True)
        env.close()
        successes = sum(e["success"] for e in episodes)
        results[task] = {
            "env_id": TASKS[task],
            "success_rate": successes / max(1, len(episodes)),
            "successes": successes,
            "episodes": episodes,
        }
        if verbose:
            print(f"[{task}] success rate {successes}/{len(episodes)}", flush=True)

    total = sum(len(r["episodes"]) for r in results.values())
    return {
        "method": method,
        "tasks": results,
        "mean_success_rate": sum(r["successes"] for r in results.values()) / max(1, total),
    }


def main(argv=None):
    from .policies import POLICIES, load_policy

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--policy", required=True, choices=sorted(POLICIES))
    parser.add_argument("--checkpoint", required=True, help="fine-tuned checkpoint of the policy")
    parser.add_argument("--method", default="ppc", choices=["ppc", "bare"])
    parser.add_argument("--tasks", nargs="+", default=["dynamic"],
                        help="task names or groups (all, dynamic, static, moving, accelerating, irregular)")
    parser.add_argument("--episodes", type=int, default=NUM_EPISODES)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, default=None, help="where to write the results as JSON")
    args = parser.parse_args(argv)

    tasks = resolve_tasks(args.tasks)
    # The simulator is imported before the policy so that it initialises the GPU first.
    import nebula.benchmarks  # noqa: F401

    spec = POLICIES[args.policy]
    policy = load_policy(args.policy, args.checkpoint, device=args.device)
    config = PPCConfig(chunk_length=spec.chunk_length)
    print(f"policy={args.policy} method={args.method} tasks={tasks} "
          f"T={config.chunk_length} K={config.min_exec_steps} H_eff={config.exec_horizon}", flush=True)

    results = evaluate(
        policy, tasks, method=args.method, config=config,
        velocity_consistent_pose=spec.velocity_consistent_pose,
        num_episodes=args.episodes, seed=args.seed,
    )
    results["policy"] = args.policy
    results["checkpoint"] = str(args.checkpoint)

    print("\nSuccess rate")
    for task, result in results["tasks"].items():
        print(f"  {task:20s} {100 * result['success_rate']:5.1f}%")
    print(f"  {'mean':20s} {100 * results['mean_success_rate']:5.1f}%")
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results, indent=2))
        print(f"saved to {args.output}")


if __name__ == "__main__":
    main()
