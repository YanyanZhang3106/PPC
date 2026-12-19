"""
Generic motion-planning solution for the four dynamic-cube MoveBench tasks:
  - PickAcceleratingCube
  - PickRandomWalkCube
  - PickStopAndGoCube
  - PickTeleportingCube

All four expose `base_env.cube.pose.p` and (except teleporting) `base_env._cube_velocity`.
The solver tracks the current velocity, uses adaptive look-ahead for prediction,
and auto-recovers from three failure modes:
  - velocity goes to ~0 (StopAndGo pause, or post-teleport) → stop leading
  - large cube-position jump between steps (Teleport) → back to APPROACH
  - XY drift from cube during DESCEND/GRASP → back to APPROACH

All four envs accept the same `pd_ee_delta_pose` 12-D action (6 arm + 6 gripper
replicated), so the same action builder is reused.
"""

from __future__ import annotations

import numpy as np
import torch


def _to_np(x):
    if hasattr(x, "cpu"):
        x = x.cpu().numpy()
    x = np.asarray(x)
    if x.ndim > 1:
        x = x[0]
    return x.copy()


def _elapsed_steps_of(env_like):
    visited = set()
    cur = env_like
    while cur is not None and id(cur) not in visited:
        visited.add(id(cur))
        for attr in ("_elapsed_steps", "elapsed_steps"):
            if hasattr(cur, attr):
                try:
                    return int(getattr(cur, attr))
                except Exception:
                    pass
        cur = getattr(cur, "env", None)
    return 0


def _make_action(delta_pos, gripper_val, pos_gain=5.0, max_delta=0.8):
    """12-D pd_ee_delta_pose action — 6 arm delta + 6 gripper scalars."""
    pos_action = np.clip(delta_pos * pos_gain, -max_delta, max_delta)
    rot_action = np.zeros(3)
    arm = np.concatenate([pos_action, rot_action])
    gripper = np.full(6, gripper_val)
    return np.concatenate([arm, gripper])


def _read_cube_velocity(base_env) -> np.ndarray:
    """Return [3] cube velocity, zero-corrected for StopAndGo pause phase.

    Contract across the four dynamic cube envs:
      - PickAcceleratingCube / PickMovingCube: `_cube_velocity` reflects the
        current instantaneous velocity.
      - PickRandomWalkCube: `_cube_velocity` reflects the current segment's
        velocity (direction may flip at random intervals).
      - PickStopAndGoCube: `_cube_velocity` is NOT zeroed during pause phases;
        env only skips position updates when `_is_moving[i] == False`.  The
        solver therefore needs to honour the `_is_moving` flag explicitly.
      - PickTeleportingCube: no `_cube_velocity` attribute — cube is static
        between teleports. Returns zeros.
    """
    if not hasattr(base_env, "_cube_velocity"):
        return np.zeros(3, dtype=np.float32)

    vel = _to_np(base_env._cube_velocity)

    # StopAndGo: zero out velocity when env is in the paused phase.
    is_moving = getattr(base_env, "_is_moving", None)
    if is_moving is not None:
        try:
            moving = bool(_to_np(is_moving).astype(bool).item())
            if not moving:
                return np.zeros_like(vel)
        except Exception:
            pass

    return vel


def PickDynamicCubeSolution(env, seed=None, debug=False, vis=False,
                            instruction: str = "Pick up the cube.",
                            extra_reset_options: dict | None = None,
                            hover_steps: int = 0):
    """Phase machine with optional HOVER → APPROACH → DESCEND → GRASP → LIFT.

    HOVER phase:
      TCP stays ~APPROACH_HEIGHT above the INITIAL cube xy (read right after
      reset), gripper open. During HOVER the robot does not chase the cube, so
      the recorded frames show the motion of the cube (velocity / acceleration /
      teleports / pauses) before the grasp starts.

    `extra_reset_options` merges into reset options (for `object_id` etc).
    `hover_steps` sets the HOVER duration in control steps (0 disables).
    """
    outer_env = env
    opts = {"task_instruction": instruction}
    if extra_reset_options:
        opts.update(extra_reset_options)
    env.reset(seed=seed, options=opts)
    base_env = env.unwrapped

    GRIPPER_OPEN = 0.0
    GRIPPER_CLOSED = 0.85
    APPROACH_HEIGHT = 0.08
    HOVER_HEIGHT = 0.12        # hover a bit higher so arm doesn't occlude cube
    GRASP_HEIGHT = 0.022
    LIFT_HEIGHT = 0.10

    XY_THRESH = 0.008
    GRASP_DIST_THRESH = 0.028
    GRASP_HOLD_STEPS = 15
    MAX_STEPS = 200
    TELEPORT_DETECT = 0.05     # per-step xy jump that triggers re-approach
    VEL_STATIC_EPS = 1e-3      # below this, treat as static (no lead)

    # Record HOVER target once at the start (based on initial cube xy).
    init_cube_pos = _to_np(base_env.cube.pose.p)
    hover_target = init_cube_pos.copy()
    hover_target[2] = init_cube_pos[2] + HOVER_HEIGHT

    phase = "HOVER" if hover_steps > 0 else "APPROACH"
    hover_timer = 0
    grasp_timer = 0
    lift_target_z = None
    prev_cube_pos = None

    try:
        for step_i in range(MAX_STEPS):
            tcp_pos = _to_np(base_env.agent.tcp.pose.p)
            cube_pos = _to_np(base_env.cube.pose.p)
            cube_vel = _read_cube_velocity(base_env)
            v_mag = float(np.linalg.norm(cube_vel))

            # --- Teleport / discontinuity detection ---
            if prev_cube_pos is not None:
                step_jump = float(np.linalg.norm(cube_pos[:2] - prev_cube_pos[:2]))
                if step_jump > TELEPORT_DETECT and phase != "LIFT":
                    phase = "APPROACH"
                    grasp_timer = 0
                    if debug:
                        print(f"Step {step_i}: teleport/jump {step_jump:.3f} → APPROACH")
            prev_cube_pos = cube_pos

            # Adaptive look-ahead: zero for paused/post-teleport cube, short for slow,
            # moderate for fast.
            if v_mag < VEL_STATIC_EPS:
                lead = 0.0
            else:
                # base_env.control_timestep is per-step dt; lead by a few frames.
                lead = 0.3 if v_mag > 0.02 else 0.15

            if phase == "HOVER":
                # Stay above initial cube xy; do NOT chase cube. Let env dynamics play out.
                action = _make_action(hover_target - tcp_pos, GRIPPER_OPEN, pos_gain=6.0)
                hover_timer += 1
                if hover_timer >= hover_steps:
                    phase = "APPROACH"
                    if debug:
                        print(f"Step {step_i}: HOVER({hover_timer})→APPROACH")
                obs, reward, terminated, truncated, info = env.step(action)
                continue

            if phase == "APPROACH":
                target = cube_pos + cube_vel * lead
                target[2] = cube_pos[2] + APPROACH_HEIGHT

                xy_dist = float(np.linalg.norm(tcp_pos[:2] - cube_pos[:2]))
                z_ok = abs(tcp_pos[2] - target[2]) < 0.02

                if xy_dist < XY_THRESH and z_ok:
                    phase = "DESCEND"
                    if debug:
                        print(f"Step {step_i}: APPROACH→DESCEND xy={xy_dist:.4f}")

                action = _make_action(target - tcp_pos, GRIPPER_OPEN, pos_gain=8.0)

            elif phase == "DESCEND":
                target = cube_pos + cube_vel * min(lead, 0.1)
                target[2] = cube_pos[2] + GRASP_HEIGHT

                action = _make_action(target - tcp_pos, GRIPPER_OPEN, pos_gain=10.0)

                dist_3d = float(np.linalg.norm(tcp_pos - cube_pos))
                if dist_3d < GRASP_DIST_THRESH:
                    phase = "GRASP"
                    grasp_timer = 0
                    if debug:
                        print(f"Step {step_i}: DESCEND→GRASP dist={dist_3d:.4f}")

                xy_dist = float(np.linalg.norm(tcp_pos[:2] - cube_pos[:2]))
                if xy_dist > 0.04:
                    phase = "APPROACH"
                    if debug:
                        print(f"Step {step_i}: DESCEND drift → APPROACH")

            elif phase == "GRASP":
                target = cube_pos + cube_vel * min(lead, 0.05)
                target[2] = cube_pos[2] + GRASP_HEIGHT

                action = _make_action(target - tcp_pos, GRIPPER_CLOSED, pos_gain=10.0)
                grasp_timer += 1

                if grasp_timer >= GRASP_HOLD_STEPS:
                    is_grasped = base_env.agent.is_grasping(base_env.cube)[0].item()
                    if is_grasped:
                        phase = "LIFT"
                        lift_target_z = tcp_pos[2] + LIFT_HEIGHT
                        if debug:
                            print(f"Step {step_i}: GRASP→LIFT")
                    else:
                        phase = "APPROACH"
                        if debug:
                            print(f"Step {step_i}: GRASP failed, retry")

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
        print(f"PickDynamicCubeSolution error: {e}")
        import traceback
        traceback.print_exc()
        return [{"success": torch.tensor(False),
                 "elapsed_steps": torch.tensor(_elapsed_steps_of(outer_env))}]


# Per-env aliases — same behaviour, distinct names for clarity in the registry.
def MoveBenchPickAcceleratingCubeSolution(env, **kw):
    return PickDynamicCubeSolution(env, **kw)


def MoveBenchPickRandomWalkCubeSolution(env, **kw):
    return PickDynamicCubeSolution(env, **kw)


def MoveBenchPickStopAndGoCubeSolution(env, **kw):
    return PickDynamicCubeSolution(env, **kw)


def MoveBenchPickTeleportingCubeSolution(env, **kw):
    return PickDynamicCubeSolution(env, **kw)
