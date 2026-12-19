import numpy as np
import sapien
from nebula.benchmarks.capabilities.spatial.hard.push_cube import SpatialPushCubeHardEnv
from nebula.data.generation.motionplanning.panda.motionplanner import PandaArmMotionPlanningSolver
from nebula.data.generation.motionplanning.panda.utils import compute_push_info_by_obb, get_actor_obb

def SpatialPushCubeHardSolution(env: SpatialPushCubeHardEnv, seed=None, debug=False, vis=False):
    env.reset(seed=seed)
    planner = PandaArmMotionPlanningSolver(
        env, debug=debug, vis=vis,
        base_pose=env.unwrapped.agent.robot.pose,
        visualize_target_grasp_pose=vis, print_env_info=False)
    FINGER_LENGTH = 0.025
    env = env.unwrapped
    cube = env.obj

    # For fence task: push to center of enclosure or away from it
    fc = env._fence_center
    od = env._opening_dir
    if env.task_type == "push_inside":
        goal_target = np.array([fc[0], fc[1], env.cube_half_size])
    else:
        goal_target = np.array([fc[0], fc[1] + od * 0.15, env.cube_half_size])

    cube_pos = cube.pose.sp.p
    goal_pos = goal_target
    if hasattr(cube_pos, 'cpu'): cube_pos = cube_pos.cpu().numpy()
    if hasattr(goal_pos, 'cpu'): goal_pos = goal_pos.cpu().numpy()
    if cube_pos.ndim > 1: cube_pos = cube_pos[0]
    if goal_pos.ndim > 1: goal_pos = goal_pos[0]

    push_direction = goal_pos - cube_pos
    push_direction[2] = 0
    push_direction = push_direction / np.linalg.norm(push_direction)

    planner.close_gripper()
    obb = get_actor_obb(cube)
    approaching = np.array([0, 0, -1])
    push_info = compute_push_info_by_obb(obb, approaching=approaching,
        target_closing=push_direction, depth=FINGER_LENGTH)
    closing = push_info["closing"]

    push_height = cube_pos[2] - 0.01
    start_pos = cube_pos - push_direction * 0.04
    start_pos[2] = push_height
    planner.move_to_pose_with_screw(env.agent.build_grasp_pose(approaching, closing, start_pos))

    push_end = goal_pos.copy()
    push_end[2] = push_height
    push_end -= push_direction * 0.02
    res = planner.move_to_pose_with_screw(env.agent.build_grasp_pose(approaching, closing, push_end))

    final_pos = push_end + np.array([0, 0, 0.1])
    planner.move_to_pose_with_screw(env.agent.build_grasp_pose(approaching, closing, final_pos))
    planner.close()
    return res
