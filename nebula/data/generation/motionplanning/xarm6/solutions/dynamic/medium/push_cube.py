import numpy as np
import sapien
from nebula.benchmarks.capabilities.dynamic.medium.push_cube import DynamicPushCubeMediumEnv
from nebula.data.generation.motionplanning.xarm6.motionplanner import XArmMotionPlanningSolver, NUM_ARM_JOINTS, OPEN

def _get_pos(actor):
    p = actor.pose.sp.p
    if hasattr(p, 'cpu'): p = p.cpu().numpy()
    if p.ndim > 1: p = p[0]
    return p.copy()

def _push_toward(env, planner, cube, goal_pos):
    """Read cube CURRENT position, approach from behind, push toward goal."""
    cube_pos = _get_pos(cube)
    push_dir = goal_pos - cube_pos
    push_dir[2] = 0
    dist = np.linalg.norm(push_dir[:2])
    if dist < 0.01:
        return
    push_dir = push_dir / dist

    approaching = np.array([0, 0, -1])
    closing = push_dir.copy()
    closing[2] = 0
    closing = closing / np.linalg.norm(closing)

    push_height = cube_pos[2]
    behind_2d = cube_pos[:2] - push_dir[:2] * 0.06

    # Approach from above behind position
    above_pos = np.array([behind_2d[0], behind_2d[1], push_height + 0.10])
    planner.move_to_pose_with_screw(
        env.agent.build_grasp_pose(approaching, closing, above_pos))

    # Lower to push height
    contact_pos = np.array([behind_2d[0], behind_2d[1], push_height])
    planner.move_to_pose_with_screw(
        env.agent.build_grasp_pose(approaching, closing, contact_pos))

    # Push through toward goal
    stroke = min(dist, 0.15)
    push_end_2d = cube_pos[:2] + push_dir[:2] * stroke
    end_pos = np.array([push_end_2d[0], push_end_2d[1], push_height])
    planner.move_to_pose_with_screw(
        env.agent.build_grasp_pose(approaching, closing, end_pos))

    # Retract up
    up_pos = end_pos.copy()
    up_pos[2] += 0.1
    planner.move_to_pose_with_screw(
        env.agent.build_grasp_pose(approaching, closing, up_pos))

def DynamicPushCubeMediumSolution(env: DynamicPushCubeMediumEnv, seed=None, debug=False, vis=False):
    """
    1. Wait for collision to happen and cube to settle
    2. Read cube's displaced position
    3. Approach from behind (opposite side from goal)
    4. Push toward goal
    """
    env.reset(seed=seed)
    planner = XArmMotionPlanningSolver(
        env, debug=debug, vis=vis,
        base_pose=env.unwrapped.agent.robot.pose,
        visualize_target_grasp_pose=vis, print_env_info=False)
    env_u = env.unwrapped
    cube = env_u.obj
    goal = env_u.goal_region

    # Phase 1: Idle with closed gripper until collision happens and cube settles
    from nebula.data.generation.motionplanning.xarm6.motionplanner import CLOSED
    planner.gripper_state = CLOSED  # set closed without executing open/close animation
    qpos_arm = env_u.agent.robot.get_qpos()[0, :NUM_ARM_JOINTS].cpu().numpy()
    n_gripper = len(env_u.agent.robot.get_qpos()[0]) - NUM_ARM_JOINTS
    gripper = np.full(n_gripper, CLOSED)
    # Wait for collision + 10 extra steps to settle
    max_wait = env_u._collision_step + 15
    for _ in range(max_wait):
        action = np.hstack([qpos_arm, gripper])
        env.step(action)
        planner.elapsed_steps += 1

    # Phase 2: Read cube's ACTUAL position after collision
    goal_pos = _get_pos(goal)

    # Phase 3: Push from behind toward goal
    _push_toward(env_u, planner, cube, goal_pos)

    # Phase 4: Check if need another push
    threshold = env_u.goal_radius + env_u.cube_half_size * np.sqrt(2)
    cube_pos = _get_pos(cube)
    dist = np.linalg.norm(cube_pos[:2] - goal_pos[:2])
    if dist > threshold:
        _push_toward(env_u, planner, cube, goal_pos)

    res = planner.open_gripper()
    planner.close()
    return res
