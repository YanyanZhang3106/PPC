"""
Speed-binned motion-planning solutions for PickMovingCube{Easy,Medium,Hard}.

Differ from the base MoveBenchPickMovingCubeSolution only in the APPROACH-phase
lead time. Rationale:

  - Longer lead (Hard) teaches the VLA to 'plan for the chunk-horizon' when the cube
    is moving fast enough that within-chunk displacement is significant.
  - Shorter lead (Easy) is adequate when the cube barely moves within a chunk.
  - DESCEND / GRASP phases keep small leads (near-tracking) since precise grasp
    geometry dominates at close distance.
"""

from functools import partial

import numpy as np
import torch

from .pick_moving_cube import _elapsed_steps_of, _make_action, _to_np


def _solve_with_lead(env, seed, debug, vis, approach_lead, descend_lead=0.1,
                      grasp_lead=0.05, xy_thresh=0.008, descend_failsafe=0.04):
    """Generic solve with speed-adaptive phase parameters."""
    outer_env = env
    env.reset(seed=seed, options={"task_instruction": "Pick up the cube."})
    base_env = env.unwrapped

    GRIPPER_OPEN = 0.0
    GRIPPER_CLOSED = 0.85
    APPROACH_HEIGHT = 0.08
    GRASP_HEIGHT = 0.022
    LIFT_HEIGHT = 0.10
    XY_THRESH = xy_thresh
    GRASP_DIST_THRESH = 0.028
    GRASP_HOLD_STEPS = 15
    MAX_STEPS = 200

    phase = "APPROACH"
    grasp_timer = 0
    lift_target_z = None

    try:
        for step_i in range(MAX_STEPS):
            tcp_pos = _to_np(base_env.agent.tcp.pose.p)
            cube_pos = _to_np(base_env.cube.pose.p)
            cube_vel = _to_np(base_env._cube_velocity)

            if phase == "APPROACH":
                target = cube_pos + cube_vel * approach_lead
                target[2] = cube_pos[2] + APPROACH_HEIGHT
                # Arrived-at-intercept-point check: distance to TARGET, not to the current
                # cube (the distance to the cube stays above the lead distance).
                xy_dist_to_target = np.linalg.norm(tcp_pos[:2] - target[:2])
                z_ok = abs(tcp_pos[2] - target[2]) < 0.02
                if xy_dist_to_target < XY_THRESH and z_ok:
                    phase = "DESCEND"
                action = _make_action(target - tcp_pos, GRIPPER_OPEN, pos_gain=8.0)

            elif phase == "DESCEND":
                target = cube_pos + cube_vel * descend_lead
                target[2] = cube_pos[2] + GRASP_HEIGHT
                action = _make_action(target - tcp_pos, GRIPPER_OPEN, pos_gain=10.0)
                dist_3d = np.linalg.norm(tcp_pos - cube_pos)
                if dist_3d < GRASP_DIST_THRESH:
                    phase = "GRASP"
                    grasp_timer = 0
                xy_dist = np.linalg.norm(tcp_pos[:2] - cube_pos[:2])
                if xy_dist > descend_failsafe:
                    phase = "APPROACH"

            elif phase == "GRASP":
                target = cube_pos + cube_vel * grasp_lead
                target[2] = cube_pos[2] + GRASP_HEIGHT
                action = _make_action(target - tcp_pos, GRIPPER_CLOSED, pos_gain=10.0)
                grasp_timer += 1
                if grasp_timer >= GRASP_HOLD_STEPS:
                    is_grasped = base_env.agent.is_grasping(base_env.cube)[0].item()
                    if is_grasped:
                        phase = "LIFT"
                        lift_target_z = tcp_pos[2] + LIFT_HEIGHT
                    else:
                        phase = "APPROACH"

            elif phase == "LIFT":
                target = tcp_pos.copy()
                target[2] = lift_target_z
                action = _make_action(target - tcp_pos, GRIPPER_CLOSED, pos_gain=5.0)
                eval_info = base_env.evaluate()
                if eval_info["success"][0].item():
                    for _ in range(10):
                        env.step(np.concatenate([np.zeros(6), np.full(6, GRIPPER_CLOSED)]))
                    eval_info = base_env.evaluate()
                    success = eval_info["success"]
                    if not isinstance(success, torch.Tensor):
                        success = torch.tensor(success)
                    return [{"success": success,
                             "elapsed_steps": torch.tensor(_elapsed_steps_of(outer_env))}]

            obs, reward, terminated, truncated, info = env.step(action)

        eval_info = base_env.evaluate()
        success = eval_info["success"]
        if not isinstance(success, torch.Tensor):
            success = torch.tensor(success)
        return [{"success": success,
                 "elapsed_steps": torch.tensor(_elapsed_steps_of(outer_env))}]

    except Exception as e:
        print(f"PickMovingCubeBin solution error: {e}")
        import traceback
        traceback.print_exc()
        return [{"success": torch.tensor(False),
                 "elapsed_steps": torch.tensor(_elapsed_steps_of(outer_env))}]


def MoveBenchPickMovingCubeEasySolution(env, seed=None, debug=False, vis=False):
    """1-2 cm/s: the cube barely moves within a chunk, so conservative leads suffice."""
    return _solve_with_lead(
        env, seed, debug, vis,
        approach_lead=0.3, descend_lead=0.1, grasp_lead=0.05,
        xy_thresh=0.008, descend_failsafe=0.04,
    )


def MoveBenchPickMovingCubeMediumSolution(env, seed=None, debug=False, vis=False):
    """2-4 cm/s: stronger anticipation during descent, to avoid failsafe resets."""
    return _solve_with_lead(
        env, seed, debug, vis,
        approach_lead=0.8, descend_lead=0.25, grasp_lead=0.15,
        xy_thresh=0.015, descend_failsafe=0.08,
    )


def MoveBenchPickMovingCubeHardSolution(env, seed=None, debug=False, vis=False):
    """4-8 cm/s. The descend and grasp leads stay short: lead * speed must remain
    below the grasp tolerance, otherwise the robot hovers ahead of the cube without
    triggering the grasp. The approach lead is moderate (1.0 s) so that the intercept
    point stays inside the reach of the arm.
    """
    return _solve_with_lead(
        env, seed, debug, vis,
        approach_lead=1.0, descend_lead=0.15, grasp_lead=0.1,
        xy_thresh=0.025, descend_failsafe=0.12,
    )
