"""
Motion planning solution for MoveBench-PickStaticCube-v0.

Uses pd_ee_delta_pose control. No velocity prediction needed.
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
    pos_action = np.clip(delta_pos * pos_gain, -max_delta, max_delta)
    arm = np.concatenate([pos_action, np.zeros(3)])
    gripper = np.full(6, gripper_val)
    return np.concatenate([arm, gripper])


def MoveBenchPickStaticCubeSolution(env, seed=None, debug=False, vis=False,
                                      instruction: str = "Pick up the cube.",
                                      extra_reset_options: dict | None = None):
    outer_env = env
    opts = {"task_instruction": instruction}
    if extra_reset_options:
        opts.update(extra_reset_options)
    env.reset(seed=seed, options=opts)
    base_env = env.unwrapped

    GRIPPER_OPEN = 0.0
    GRIPPER_CLOSED = 0.85
    APPROACH_HEIGHT = 0.08
    GRASP_HEIGHT = 0.022
    LIFT_HEIGHT = 0.10
    XY_THRESH = 0.008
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

            if phase == "APPROACH":
                target = cube_pos.copy()
                target[2] = cube_pos[2] + APPROACH_HEIGHT

                xy_dist = np.linalg.norm(tcp_pos[:2] - cube_pos[:2])
                z_ok = abs(tcp_pos[2] - target[2]) < 0.02

                if xy_dist < XY_THRESH and z_ok:
                    phase = "DESCEND"
                    if debug:
                        print(f"Step {step_i}: APPROACH->DESCEND xy={xy_dist:.4f}")

                action = _make_action(target - tcp_pos, GRIPPER_OPEN, pos_gain=8.0)

            elif phase == "DESCEND":
                target = cube_pos.copy()
                target[2] = cube_pos[2] + GRASP_HEIGHT

                action = _make_action(target - tcp_pos, GRIPPER_OPEN, pos_gain=10.0)

                dist_3d = np.linalg.norm(tcp_pos - cube_pos)
                if dist_3d < GRASP_DIST_THRESH:
                    phase = "GRASP"
                    grasp_timer = 0
                    if debug:
                        print(f"Step {step_i}: DESCEND->GRASP dist={dist_3d:.4f}")

            elif phase == "GRASP":
                target = cube_pos.copy()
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
        print(f"MoveBenchPickStaticCubeSolution error: {e}")
        import traceback
        traceback.print_exc()
        return [{"success": torch.tensor(False),
                 "elapsed_steps": torch.tensor(_elapsed_steps_of(outer_env))}]
