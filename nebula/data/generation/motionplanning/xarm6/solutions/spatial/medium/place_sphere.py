import numpy as np
import sapien
from transforms3d.euler import euler2quat

from nebula.benchmarks.capabilities.spatial.medium.place_sphere import SpatialPlaceSphereMediumEnv
from nebula.data.generation.motionplanning.xarm6.motionplanner import XArmMotionPlanningSolver

def SpatialPlaceSphereMediumSolution(env: SpatialPlaceSphereMediumEnv, seed=None, debug=False, vis=False):
    """
    Motion planning solution for Spatial-PlaceSphere-Medium task.

    Task: Place the blue sphere into the target bin according to a randomly assigned command (upper or lower).
    There are two bins: one on top of a cuboid (upper) and one on the table (lower).
    Each episode, the target bin is randomly chosen: "upper" (on cuboid) or "lower" (on table).

    Steps:
    1. Reach above the sphere
    2. Grasp the sphere
    3. Lift the sphere
    4. Move above the target bin
    5. Lower to place the sphere in the bin
    6. Release the sphere
    """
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
    env = env.unwrapped

    sphere = env.obj
    # The target bin is set in _initialize_episode (upper or lower based on random choice)
    bin_target = env.target_bin

    approaching = np.array([0, 0, -1])
    target_closing = env.agent.tcp.pose.to_transformation_matrix()[0, :3, 1].cpu().numpy()
    # Use TCP's current closing direction to avoid unnecessary arm rotation
    closing = target_closing - (approaching @ target_closing) * approaching
    closing = closing / np.linalg.norm(closing)

    # Convert sphere position to numpy if it's a torch tensor
    sphere_pos = sphere.pose.sp.p
    if hasattr(sphere_pos, 'cpu'):
        sphere_pos = sphere_pos.cpu().numpy()
    if sphere_pos.ndim > 1:
        sphere_pos = sphere_pos[0]

    grasp_pose = env.agent.build_grasp_pose(approaching, closing, sphere_pos)

    # -------------------------------------------------------------------------- #
    # Reach above sphere
    # -------------------------------------------------------------------------- #
    reach_pose = grasp_pose * sapien.Pose([0, 0, -0.08])
    res = planner.move_to_pose_with_screw(reach_pose)
    if not res:
        print("Failed to reach the sphere")
        planner.close()
        return res

    # -------------------------------------------------------------------------- #
    # Grasp
    # -------------------------------------------------------------------------- #
    res = planner.move_to_pose_with_screw(grasp_pose)
    if not res:
        print("Failed to move to grasp pose")
        planner.close()
        return res
    planner.close_gripper()

    # -------------------------------------------------------------------------- #
    # Lift
    # -------------------------------------------------------------------------- #
    lift_pose = sapien.Pose([0, 0, 0.08]) * grasp_pose
    res = planner.move_to_pose_with_screw(lift_pose)
    if not res:
        print("Failed to lift the sphere")
        planner.close()
        return res

    # -------------------------------------------------------------------------- #
    # Reach to bin with proper height adjustment
    # -------------------------------------------------------------------------- #
    # Convert bin position to numpy if it's a torch tensor
    bin_pos = bin_target.pose.sp.p
    if hasattr(bin_pos, 'cpu'):
        bin_pos = bin_pos.cpu().numpy()
    if bin_pos.ndim > 1:
        bin_pos = bin_pos[0]

    bin_height = env.block_half_size[0]  # height of the bin base
    sphere_radius = env.radius
    clearance = 0.01  # Safety clearance above bin
    reach_position = bin_pos.copy()
    reach_position[2] += bin_height + sphere_radius + clearance

    # Create reach pose maintaining grasp orientation
    reach_pose = sapien.Pose(reach_position, grasp_pose.q)
    res = planner.move_to_pose_with_screw(reach_pose)
    if not res:
        print("Failed to reach the bin")
        planner.close()
        return res

    # -------------------------------------------------------------------------- #
    # Place in bin (lower to exact placement height)
    # -------------------------------------------------------------------------- #
    place_position = bin_pos.copy()
    place_position[2] += bin_height + sphere_radius
    place_pose = sapien.Pose(place_position, grasp_pose.q)
    planner.move_to_pose_with_screw(place_pose)

    # Open gripper to release sphere
    res = planner.open_gripper()

    planner.close()
    return res
