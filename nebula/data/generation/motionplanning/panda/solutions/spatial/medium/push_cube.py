import numpy as np
import sapien
from transforms3d.euler import euler2quat

from nebula.benchmarks.capabilities.spatial.medium.push_cube import SpatialPushCubeMediumEnv
from nebula.data.generation.motionplanning.panda.motionplanner import PandaArmMotionPlanningSolver
from nebula.data.generation.motionplanning.panda.utils import compute_push_info_by_obb, get_actor_obb

def SpatialPushCubeMediumSolution(env: SpatialPushCubeMediumEnv, seed=None, debug=False, vis=False):
    """
    Motion planning solution for Spatial-PushCube-Medium task.
    
    Task: Push the cube to the target area according to a randomly assigned command (upper or lower).
    The cube starts at one end of a long cuboid. There is a target area at the other end of the cuboid (on top),
    and another target area on the table close to the cuboid.
    
    Steps:
    1. Close gripper for pushing
    2. Determine target type (upper or lower)
    3. Compute push direction from cube to target
    4. Position behind the cube
    5. Push the cube toward the target (adjust height based on target type)
    6. Retract to safe position
    """
    env.reset(seed=seed)
    planner = PandaArmMotionPlanningSolver(
        env,
        debug=debug,
        vis=vis,
        base_pose=env.unwrapped.agent.robot.pose,
        visualize_target_grasp_pose=vis,
        print_env_info=False,
    )

    FINGER_LENGTH = 0.025
    env = env.unwrapped

    cube = env.obj
    # The target is set in _initialize_episode (upper or lower based on random choice)
    target = env.target
    target_type = env.target_type  # "upper" or "lower"

    # Get positions (convert to numpy if needed)
    cube_pos = cube.pose.sp.p
    target_pos = target.pose.sp.p
    if hasattr(cube_pos, 'cpu'):
        cube_pos = cube_pos.cpu().numpy()
    if hasattr(target_pos, 'cpu'):
        target_pos = target_pos.cpu().numpy()
    # Handle batch dimension if present
    if cube_pos.ndim > 1:
        cube_pos = cube_pos[0]
    if target_pos.ndim > 1:
        target_pos = target_pos[0]
    
    # Compute push direction (from cube to target)
    push_direction = target_pos - cube_pos
    push_direction[2] = 0  # Only push in xy plane
    push_direction = push_direction / np.linalg.norm(push_direction)

    # Close gripper for pushing
    planner.close_gripper()

    # Get OBB and compute push info
    obb = get_actor_obb(cube)
    approaching = np.array([0, 0, -1])  # Approach from above
    target_closing = push_direction  # Push direction becomes the closing direction
    push_info = compute_push_info_by_obb(
        obb,
        approaching=approaching,
        target_closing=target_closing,
        depth=FINGER_LENGTH,
    )
    closing = push_info["closing"]

    # Determine push height - use cube's current height for both cases
    # For upper target: push along the cuboid (cube is already on top)
    # For lower target: push from cube's current position to push it off the cuboid
    push_height = cube_pos[2] - 0.01  # Slightly below cube center for better contact

    # Compute start position behind the cube (opposite to push direction)
    start_pos = cube_pos - push_direction * 0.04
    start_pos[2] = push_height

    # First move to a safe height above the start position to avoid hitting the cube
    above_start = start_pos.copy()
    above_start[2] = push_height + 0.08  # well above cuboid surface
    above_pose = env.agent.build_grasp_pose(approaching, closing, above_start)
    planner.move_to_pose_with_screw(above_pose)

    # Then descend to push height
    push_start_pose = env.agent.build_grasp_pose(approaching, closing, start_pos)
    planner.move_to_pose_with_screw(push_start_pose)

    # Push to target (slightly before target center to avoid overshooting)
    # Push just enough to reach target area edge, not center
    target_radius = 0.05  # target_radius from env
    cube_diag = 0.02 * np.sqrt(2)
    stop_dist = max(target_radius - cube_diag - 0.01, 0.02)
    push_end = target_pos.copy()
    push_end[2] = push_height
    push_end = push_end - push_direction * stop_dist
    push_end_pose = env.agent.build_grasp_pose(approaching, closing, push_end)
    res = planner.move_to_pose_with_screw(push_end_pose)
    
    # Move up to safe position
    final_pos = push_end + np.array([0, 0, 0.1])
    final_pose = env.agent.build_grasp_pose(approaching, closing, final_pos)
    planner.move_to_pose_with_screw(final_pose)

    planner.close()
    return res

