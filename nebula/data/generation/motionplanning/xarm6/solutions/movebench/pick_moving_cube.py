"""
Motion planning solution for MoveBench-PickMovingCube-v0.

Uses pd_ee_delta_pose control with predictive tracking.
Phases:
  1. APPROACH: Move above cube with velocity prediction
  2. DESCEND: Lower to grasp height while tracking
  3. GRASP: Close gripper
  4. LIFT: Lift cube
"""

import numpy as np
import torch


def _to_np(x):
    if hasattr(x, 'cpu'):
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
    """Create 12D pd_ee_delta_pose action.

    delta_pos: (3,) desired position offset
    gripper_val: scalar, 0=open, 0.85=closed
    """
    pos_action = np.clip(delta_pos * pos_gain, -max_delta, max_delta)
    rot_action = np.zeros(3)
    arm = np.concatenate([pos_action, rot_action])
    gripper = np.full(6, gripper_val)
    return np.concatenate([arm, gripper])


def MoveBenchPickMovingCubeSolution(env, seed=None, debug=False, vis=False):
    outer_env = env
    env.reset(seed=seed, options={"task_instruction": "Pick up the cube."})
    base_env = env.unwrapped

    GRIPPER_OPEN = 0.0
    GRIPPER_CLOSED = 0.85
    APPROACH_HEIGHT = 0.08
    GRASP_HEIGHT = 0.022      # TCP above cube center (~22mm)
    LIFT_HEIGHT = 0.10
    XY_THRESH = 0.008
    GRASP_DIST_THRESH = 0.028 # Trigger grasp when close enough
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
                # Lead is speed-adaptive so fast cubes get enough prediction
                # horizon and slow cubes don't overshoot.
                v_mag = float(np.linalg.norm(cube_vel))
                lead_time = 0.3 if v_mag > 0.02 else 0.15
                target = cube_pos + cube_vel * lead_time
                target[2] = cube_pos[2] + APPROACH_HEIGHT

                # P-control of a moving reference has a steady-state tracking error
                # of about ref_velocity / pos_gain (1.1 cm at pos_gain=8 and
                # v=9 cm/s). The threshold grows with the speed so that it absorbs
                # the tracking error plus a small margin.
                xy_to_target = np.linalg.norm(tcp_pos[:2] - target[:2])
                z_ok = abs(tcp_pos[2] - target[2]) < 0.02

                xy_thresh_dyn = max(XY_THRESH, v_mag / 8.0 + 0.005)

                if xy_to_target < xy_thresh_dyn and z_ok:
                    phase = "DESCEND"
                    if debug:
                        print(f"Step {step_i}: APPROACH->DESCEND "
                              f"xy_tgt={xy_to_target:.4f} thresh={xy_thresh_dyn:.4f}")

                action = _make_action(target - tcp_pos, GRIPPER_OPEN, pos_gain=8.0)

            elif phase == "DESCEND":
                # Track cube XY with small lead, move down
                target = cube_pos + cube_vel * 0.1
                target[2] = cube_pos[2] + GRASP_HEIGHT

                action = _make_action(target - tcp_pos, GRIPPER_OPEN, pos_gain=10.0)

                dist_3d = np.linalg.norm(tcp_pos - cube_pos)
                if dist_3d < GRASP_DIST_THRESH:
                    phase = "GRASP"
                    grasp_timer = 0
                    if debug:
                        print(f"Step {step_i}: DESCEND->GRASP dist={dist_3d:.4f}")

                # Failsafe: cube moved away
                xy_dist = np.linalg.norm(tcp_pos[:2] - cube_pos[:2])
                if xy_dist > 0.04:
                    phase = "APPROACH"

            elif phase == "GRASP":
                # Stay at cube, close gripper
                target = cube_pos + cube_vel * 0.05
                target[2] = cube_pos[2] + GRASP_HEIGHT

                action = _make_action(target - tcp_pos, GRIPPER_CLOSED, pos_gain=10.0)
                grasp_timer += 1

                if grasp_timer >= GRASP_HOLD_STEPS:
                    is_grasped = base_env.agent.is_grasping(base_env.cube)[0].item()
                    if is_grasped:
                        phase = "LIFT"
                        lift_target_z = tcp_pos[2] + LIFT_HEIGHT
                        if debug:
                            print(f"Step {step_i}: GRASP->LIFT")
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
                    # Hold steady for stability
                    for _ in range(10):
                        env.step(np.concatenate([np.zeros(6), np.full(6, GRIPPER_CLOSED)]))

                    eval_info = base_env.evaluate()
                    success = eval_info["success"]
                    if not isinstance(success, torch.Tensor):
                        success = torch.tensor(success)
                    return [{"success": success,
                             "elapsed_steps": torch.tensor(_elapsed_steps_of(outer_env))}]

            obs, reward, terminated, truncated, info = env.step(action)

        # Timeout
        eval_info = base_env.evaluate()
        success = eval_info["success"]
        if not isinstance(success, torch.Tensor):
            success = torch.tensor(success)
        return [{"success": success,
                 "elapsed_steps": torch.tensor(_elapsed_steps_of(outer_env))}]

    except Exception as e:
        print(f"MoveBenchPickMovingCubeSolution error: {e}")
        import traceback
        traceback.print_exc()
        return [{"success": torch.tensor(False),
                 "elapsed_steps": torch.tensor(_elapsed_steps_of(outer_env))}]
