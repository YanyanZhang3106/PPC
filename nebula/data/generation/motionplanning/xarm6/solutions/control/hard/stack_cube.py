import numpy as np
import sapien
import torch

from nebula.benchmarks.capabilities.control.hard.stack_cube import ControlStackCubeHardEnv
from nebula.data.generation.motionplanning.panda.utils import compute_grasp_info_by_obb, get_actor_obb
from nebula.data.generation.motionplanning.xarm6.motionplanner import XArmMotionPlanningSolver

CUBE_HALF = 0.02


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


def _grasp_and_place_cube(planner, env_u, cube, place_xyz, approaching, target_closing, finger_length):
    obb = get_actor_obb(cube)
    grasp_info = compute_grasp_info_by_obb(
        obb,
        approaching=approaching,
        target_closing=target_closing,
        depth=finger_length,
    )
    closing = grasp_info["closing"]
    cube_pos = _np_pos(cube)
    grasp_pose = env_u.agent.build_grasp_pose(approaching, closing, cube_pos)

    if planner.move_to_pose_with_screw(grasp_pose * sapien.Pose([0, 0, -0.08])) == -1:
        return False
    if planner.move_to_pose_with_screw(grasp_pose) == -1:
        return False
    planner.close_gripper()

    if planner.move_to_pose_with_screw(sapien.Pose([0, 0, 0.13]) * grasp_pose) == -1:
        return False

    reach_pose = sapien.Pose(np.asarray(place_xyz) + np.array([0.0, 0.0, 0.07]), grasp_pose.q)
    if planner.move_to_pose_with_screw(reach_pose) == -1:
        return False
    place_pose = sapien.Pose(np.asarray(place_xyz), grasp_pose.q)
    if planner.move_to_pose_with_screw(place_pose) == -1:
        return False

    planner.open_gripper()
    return True


def ControlStackCubeHardSolution(env: ControlStackCubeHardEnv, seed=None, debug=False, vis=False):
    """Arrange 4 cubes: red near green, blue on top, purple near arrangement."""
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

    finger_length = 0.025
    env_u = env.unwrapped
    cubeA = env_u.cubeA  # red
    cubeB = env_u.cubeB  # green
    cubeC = env_u.cubeC  # blue
    cubeD = env_u.cubeD  # purple

    approaching = np.array([0, 0, -1])
    target_closing = env_u.agent.tcp.pose.to_transformation_matrix()[0, :3, 1].cpu().numpy()

    try:
        pos_B = _np_pos(cubeB)

        red_place_xyz = np.array([pos_B[0] + 2 * CUBE_HALF + 0.005, pos_B[1], CUBE_HALF])
        if not _grasp_and_place_cube(
            planner, env_u, cubeA, red_place_xyz, approaching, target_closing, finger_length
        ):
            planner.close()
            return [{"success": torch.tensor(False), "elapsed_steps": torch.tensor(_elapsed_steps_of(outer_env))}]

        center_xy = (red_place_xyz[:2] + pos_B[:2]) / 2.0
        blue_place_xyz = np.array([center_xy[0], center_xy[1], 3 * CUBE_HALF])
        if not _grasp_and_place_cube(
            planner, env_u, cubeC, blue_place_xyz, approaching, target_closing, finger_length
        ):
            planner.close()
            return [{"success": torch.tensor(False), "elapsed_steps": torch.tensor(_elapsed_steps_of(outer_env))}]

        purple_place_xyz = np.array([red_place_xyz[0] + 2 * CUBE_HALF + 0.005, red_place_xyz[1], CUBE_HALF])
        if not _grasp_and_place_cube(
            planner, env_u, cubeD, purple_place_xyz, approaching, target_closing, finger_length
        ):
            planner.close()
            return [{"success": torch.tensor(False), "elapsed_steps": torch.tensor(_elapsed_steps_of(outer_env))}]

        planner.close()
        eval_info = env_u.evaluate()
        success = eval_info["success"]
        if not isinstance(success, torch.Tensor):
            success = torch.tensor(success)
        return [{"success": success, "elapsed_steps": torch.tensor(_elapsed_steps_of(outer_env))}]
    except Exception as e:
        print(f"ControlStackCubeHardSolution error: {e}")
        import traceback
        traceback.print_exc()
        try:
            planner.close()
        except Exception:
            pass
        return [{"success": torch.tensor(False), "elapsed_steps": torch.tensor(_elapsed_steps_of(outer_env))}]
