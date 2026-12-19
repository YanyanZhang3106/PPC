import numpy as np
import sapien
import torch

from nebula.benchmarks.capabilities.control.medium.stack_cube import ControlStackCubeMediumEnv
from nebula.data.generation.motionplanning.xarm6.motionplanner import XArmMotionPlanningSolver
from nebula.data.generation.motionplanning.panda.utils import compute_grasp_info_by_obb, get_actor_obb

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


def _grasp_and_place_cube(planner, env_u, cube, place_xy, place_z, approaching, target_closing, FINGER_LENGTH):
    """Pick cube and place at (place_xy[0], place_xy[1], place_z). Returns (success, grasp_pose for orientation)."""
    obb = get_actor_obb(cube)
    grasp_info = compute_grasp_info_by_obb(
        obb, approaching=approaching, target_closing=target_closing, depth=FINGER_LENGTH
    )
    closing = grasp_info["closing"]
    cube_pos = _np_pos(cube)
    grasp_pose = env_u.agent.build_grasp_pose(approaching, closing, cube_pos)

    reach_pose = grasp_pose * sapien.Pose([0, 0, -0.08])
    if planner.move_to_pose_with_screw(reach_pose) == -1:
        return False, grasp_pose
    if planner.move_to_pose_with_screw(grasp_pose) == -1:
        return False, grasp_pose
    planner.close_gripper()

    lift_pose = sapien.Pose([0, 0, 0.13]) * grasp_pose
    if planner.move_to_pose_with_screw(lift_pose) == -1:
        return False, grasp_pose

    reach_position = np.array([place_xy[0], place_xy[1], place_z + 0.07])
    reach_pose = sapien.Pose(reach_position, grasp_pose.q)
    if planner.move_to_pose_with_screw(reach_pose) == -1:
        return False, grasp_pose

    planner.open_gripper()
    return True, grasp_pose


def ControlStackCubeMediumSolution(env: ControlStackCubeMediumEnv, seed=None, debug=False, vis=False):
    """Place red (cubeA) next to green (cubeB), then stack blue (cubeC) on top of both."""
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
    cubeA = env_u.cubeA  # red
    cubeB = env_u.cubeB   # green
    cubeC = env_u.cubeC   # blue

    approaching = np.array([0, 0, -1])
    target_closing = env_u.agent.tcp.pose.to_transformation_matrix()[0, :3, 1].cpu().numpy()
    table_z = CUBE_HALF  # cube sits at z = cube_half_size

    try:
        # Step 1: Pick red (cubeA), place next to green (cubeB) — same height, adjacent in xy
        pos_B = _np_pos(cubeB)
        # Place red adjacent to green: offset by 2*cube_half in x so they touch
        place_red_xy = pos_B[:2] + np.array([2 * CUBE_HALF + 0.005, 0])
        place_red_z = table_z + CUBE_HALF  # top of red = table + 2*CUBE_HALF, but we place center so z = table + CUBE_HALF
        ok, _ = _grasp_and_place_cube(
            planner, env_u, cubeA, place_red_xy, place_red_z,
            approaching, target_closing, FINGER_LENGTH,
        )
        if not ok:
            planner.close()
            return [{"success": torch.tensor(False), "elapsed_steps": torch.tensor(_elapsed_steps_of(outer_env))}]

        # Step 2: Pick blue (cubeC), place on top of red and green (center between them)
        # Red is now at (place_red_xy, table_z + CUBE_HALF). Green at pos_B. Center xy for blue:
        center_xy = (place_red_xy + pos_B[:2]) / 2.0
        # Blue center z = top of red/green + half blue = table + 2*CUBE_HALF + CUBE_HALF
        place_blue_z = table_z + 2 * CUBE_HALF + CUBE_HALF
        ok, _ = _grasp_and_place_cube(
            planner, env_u, cubeC, center_xy, place_blue_z,
            approaching, target_closing, FINGER_LENGTH,
        )
        if not ok:
            planner.close()
            return [{"success": torch.tensor(False), "elapsed_steps": torch.tensor(_elapsed_steps_of(outer_env))}]

        planner.close()
        eval_info = env_u.evaluate()
        success = eval_info["success"]
        if not isinstance(success, torch.Tensor):
            success = torch.tensor(success)
        return [{"success": success, "elapsed_steps": torch.tensor(_elapsed_steps_of(outer_env))}]
    except Exception as e:
        print(f"ControlStackCubeMediumSolution error: {e}")
        import traceback
        traceback.print_exc()
        try:
            planner.close()
        except Exception:
            pass
        return [{"success": torch.tensor(False), "elapsed_steps": torch.tensor(_elapsed_steps_of(outer_env))}]
