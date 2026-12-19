import numpy as np
import sapien
from transforms3d.euler import euler2quat

from nebula.benchmarks.primary.pick_cube import PrimaryPickCubeEnv
from nebula.data.generation.motionplanning.panda.motionplanner import PandaArmMotionPlanningSolver
from nebula.data.generation.motionplanning.panda.utils import compute_grasp_info_by_obb, get_actor_obb

def PrimaryPickCubeSolution(env: PrimaryPickCubeEnv, seed=None, debug=False, vis=False):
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
    
    cube = env.cube
    goal_site = env.goal_site

    # retrieves the object oriented bounding box (trimesh box object)
    obb = get_actor_obb(cube)

    approaching = np.array([0, 0, -1])
    # get transformation matrix of the tcp pose, is default batched and on torch
    target_closing = env.agent.tcp.pose.to_transformation_matrix()[0, :3, 1].cpu().numpy()
    # we can build a simple grasp pose using this information for Panda
    grasp_info = compute_grasp_info_by_obb(
        obb,
        approaching=approaching,
        target_closing=target_closing,
        depth=FINGER_LENGTH,
    )
    closing, center = grasp_info["closing"], grasp_info["center"]
    grasp_pose = env.agent.build_grasp_pose(approaching, closing, cube.pose.sp.p)
    
    # -------------------------------------------------------------------------- #
    # Reach
    # -------------------------------------------------------------------------- #
    reach_pose = grasp_pose * sapien.Pose([0, 0, -0.05])
    planner.move_to_pose_with_screw(reach_pose)
    
    # -------------------------------------------------------------------------- #
    # Grasp
    # -------------------------------------------------------------------------- #
    planner.move_to_pose_with_screw(grasp_pose)
    planner.close_gripper()

    # -------------------------------------------------------------------------- #
    # Lift
    # -------------------------------------------------------------------------- #
    lift_pose = sapien.Pose([0, 0, 0.1]) * grasp_pose
    planner.move_to_pose_with_screw(lift_pose)
   
    # -------------------------------------------------------------------------- #
    # Move to goal position
    # -------------------------------------------------------------------------- #
    # Get goal position (where the cube center should be)
    goal_pos = goal_site.pose.sp.p.copy()
    clearance = 0.05  # Safety clearance above goal
    
    # Build a new pose for placing at the goal position
    # This ensures the cube center (not just TCP) is at the goal position
    place_grasp_pose = env.agent.build_grasp_pose(approaching, closing, goal_pos)
    
    # Move to approach position above goal (using the place grasp pose orientation)
    approach_position = goal_pos.copy()
    approach_position[2] += clearance
    approach_pose = sapien.Pose(approach_position, place_grasp_pose.q)
    planner.move_to_pose_with_screw(approach_pose)

    # -------------------------------------------------------------------------- #
    # Place at goal
    # -------------------------------------------------------------------------- #
    # Place the cube at the goal position (cube center will be at goal_pos)
    planner.move_to_pose_with_screw(place_grasp_pose)
    
    # Open gripper to release cube
    planner.open_gripper()
    
    # -------------------------------------------------------------------------- #
    # Retreat to ensure robot is static for success condition
    # -------------------------------------------------------------------------- #
    retreat_pose = sapien.Pose([0, 0, 0.05]) * place_grasp_pose
    res = planner.move_to_pose_with_screw(retreat_pose)

    planner.close()
    return res

