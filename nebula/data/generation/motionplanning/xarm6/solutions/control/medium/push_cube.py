import numpy as np
import sapien
import torch

from nebula.benchmarks.capabilities.control.medium.push_cube import ControlPushCubeMediumEnv
from nebula.data.generation.motionplanning.xarm6.motionplanner import XArmMotionPlanningSolver
from nebula.data.generation.motionplanning.panda.utils import compute_push_info_by_obb, get_actor_obb


def _np_pos(pose_or_actor):
    p = pose_or_actor.pose.p if hasattr(pose_or_actor, "pose") else pose_or_actor.p
    if hasattr(p, "cpu"):
        p = p.cpu().numpy()
    if getattr(p, "ndim", 1) == 2:
        p = p[0]
    return np.asarray(p).flatten()[:3]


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


def ControlPushCubeMediumSolution(env: ControlPushCubeMediumEnv, seed=None, debug=False, vis=False):
    """Push the cube to the goal region (medium: cube must be fully inside the circle)."""
    outer_env = env
    env.reset(seed=seed)
    planner = XArmMotionPlanningSolver(
        env,
        debug=debug,
        vis=vis,
        base_pose=env.unwrapped.agent.robot.pose,
        visualize_target_grasp_pose=vis,
        print_env_info=False,
    )

    FINGER_LENGTH = 0.025
    env_u = env.unwrapped
    cube = env_u.obj
    target = env_u.goal_region

    try:
        cube_pos = _np_pos(cube)
        target_pos = _np_pos(target)
        push_direction = target_pos - cube_pos
        push_direction[2] = 0
        nrm = np.linalg.norm(push_direction)
        if nrm < 1e-6:
            push_direction = np.array([1.0, 0.0, 0.0])
        else:
            push_direction = push_direction / nrm

        planner.close_gripper()

        obb = get_actor_obb(cube)
        approaching = np.array([0, 0, -1])
        push_info = compute_push_info_by_obb(
            obb,
            approaching=approaching,
            target_closing=push_direction,
            depth=FINGER_LENGTH,
        )
        closing = push_info["closing"]

        push_height = float(cube_pos[2])
        start_pos = cube_pos - push_direction * 0.08
        start_pos[2] = push_height
        push_start_pose = env_u.agent.build_grasp_pose(approaching, closing, start_pos)

        res = planner.move_to_pose_with_screw(push_start_pose)
        if res == -1:
            planner.close()
            return -1

        # Push to goal center (medium requires cube fully inside, so push to center)
        push_end = target_pos.copy()
        push_end[2] = push_height
        push_end_pose = env_u.agent.build_grasp_pose(approaching, closing, push_end)
        res = planner.move_to_pose_with_screw(push_end_pose)
        if res == -1:
            planner.close()
            return -1

        final_pos = push_end + np.array([0, 0, 0.1])
        final_pose = env_u.agent.build_grasp_pose(approaching, closing, final_pos)
        res = planner.move_to_pose_with_screw(final_pose)
        if res == -1:
            planner.close()
            return -1

        planner.close()
        eval_info = env_u.evaluate()
        success = eval_info["success"]
        if not isinstance(success, torch.Tensor):
            success = torch.tensor(success)
        return [{"success": success, "elapsed_steps": torch.tensor(_elapsed_steps_of(outer_env))}]
    except Exception as e:
        print(f"ControlPushCubeMediumSolution error: {e}")
        import traceback
        traceback.print_exc()
        try:
            planner.close()
        except Exception:
            pass
        return [{"success": torch.tensor(False), "elapsed_steps": torch.tensor(_elapsed_steps_of(outer_env))}]
