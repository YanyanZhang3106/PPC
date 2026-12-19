import numpy as np
import sapien
from transforms3d.euler import euler2quat

from nebula.benchmarks.capabilities.control.medium.push_cube import ControlPushCubeMediumEnv
from nebula.data.generation.motionplanning.panda.motionplanner import PandaArmMotionPlanningSolver
from nebula.data.generation.motionplanning.panda.utils import compute_push_info_by_obb, get_actor_obb

def ControlPushCubeMediumSolution(env: ControlPushCubeMediumEnv, seed=None, debug=False, vis=False):
    """
    Motion planning solution for Control-PushCube-Medium task.
    
    Task: Push the blue cube to the target region with high precision.
    
    Steps:
    1. Close gripper for pushing
    2. Compute push direction from cube to target
    3. Position behind the cube
    4. Push the cube toward the target center (with precision)
    5. Retract to safe position
    """
    env.reset(seed=seed, options={"task_instruction": "Push the blue cube to the target region"})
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
    target = env.goal_region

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
    
    # Compute push direction (from cube to target, ignoring z)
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

    # Compute start position behind the cube (opposite to push direction)
    push_height = cube_pos[2] - 0.01  # Slightly below cube center for better contact
    start_pos = cube_pos - push_direction * 0.08  # Position 8cm behind cube
    start_pos[2] = push_height
    push_start_pose = env.agent.build_grasp_pose(approaching, closing, start_pos)

    # Move to start position
    planner.move_to_pose_with_screw(push_start_pose)

    # Push to target center (Medium requires precision: cube center within 5mm of target center)
    # Push slightly before target center to avoid overshooting (similar to Easy but more precise)
    push_end = target_pos.copy()
    push_end[2] = push_height
    # For Medium, we need high precision, so push slightly before center (1cm) to allow for contact offset
    push_end = push_end - push_direction * 0.01  # Stop 1cm before target center
    push_end_pose = env.agent.build_grasp_pose(approaching, closing, push_end)
    res = planner.move_to_pose_with_screw(push_end_pose)
    
    # Move up to safe position
    final_pos = push_end + np.array([0, 0, 0.1])
    final_pose = env.agent.build_grasp_pose(approaching, closing, final_pos)
    planner.move_to_pose_with_screw(final_pose)

    planner.close()
    return res

