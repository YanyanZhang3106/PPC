import numpy as np
import sapien
from transforms3d.euler import euler2quat

from nebula.benchmarks.capabilities.control.easy.stack_cube import ControlStackCubeEasyEnv
from nebula.data.generation.motionplanning.panda.motionplanner import PandaArmMotionPlanningSolver
from nebula.data.generation.motionplanning.panda.utils import compute_grasp_info_by_obb, get_actor_obb

def ControlStackCubeEasySolution(env: ControlStackCubeEasyEnv, seed=None, debug=False, vis=False):
    """
    Motion planning solution for Control-StackCube-Easy task.
    
    Task: Stack the red cube (cubeA) on top of the green cube (cubeB).
    
    Steps:
    1. Reach above cubeA
    2. Grasp cubeA
    3. Lift cubeA
    4. Move above cubeB
    5. Lower to placement position on top of cubeB
    6. Release cubeA
    7. Retreat to ensure robot is static
    """
    env.reset(seed=seed, options={"task_instruction": "Stack the red cube on top of the green cube"})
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
    
    cubeA = env.cubeA  # Red cube to be picked up
    cubeB = env.cubeB  # Green cube to stack on top of

    # Retrieves the object oriented bounding box (trimesh box object)
    obb = get_actor_obb(cubeA)

    approaching = np.array([0, 0, -1])
    # Get transformation matrix of the tcp pose, is default batched and on torch
    target_closing = env.agent.tcp.pose.to_transformation_matrix()[0, :3, 1].cpu().numpy()
    # We can build a simple grasp pose using this information for Panda
    grasp_info = compute_grasp_info_by_obb(
        obb,
        approaching=approaching,
        target_closing=target_closing,
        depth=FINGER_LENGTH,
    )
    closing, center = grasp_info["closing"], grasp_info["center"]
    grasp_pose = env.agent.build_grasp_pose(approaching, closing, cubeA.pose.sp.p)
    
    # -------------------------------------------------------------------------- #
    # Reach above cubeA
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
    # Move to position above cubeB
    # -------------------------------------------------------------------------- #
    # Calculate target position: on top of cubeB
    # cubeA should be placed at: cubeB position + (0, 0, cube_half_size[2] * 2)
    cubeB_pos = cubeB.pose.sp.p.copy()
    cube_half_size = env.cube_half_size[2].cpu().item()  # Get z half-size (1D tensor, not 2D)
    target_z = cubeB_pos[2] + cube_half_size * 2  # Top of cubeB
    target_pos = cubeB_pos.copy()
    target_pos[2] = target_z
    
    # Build a new pose for placing at the target position
    # This ensures the cube center (not just TCP) is at the target position
    place_grasp_pose = env.agent.build_grasp_pose(approaching, closing, target_pos)
    
    # Move to approach position above target (using the place grasp pose orientation)
    clearance = 0.05  # Safety clearance above target
    approach_position = target_pos.copy()
    approach_position[2] += clearance
    approach_pose = sapien.Pose(approach_position, place_grasp_pose.q)
    planner.move_to_pose_with_screw(approach_pose)

    # -------------------------------------------------------------------------- #
    # Place on top of cubeB
    # -------------------------------------------------------------------------- #
    # Place cubeA on top of cubeB (cubeA center will be at target_pos)
    planner.move_to_pose_with_screw(place_grasp_pose)
    
    # Open gripper to release cubeA
    planner.open_gripper()
    
    # -------------------------------------------------------------------------- #
    # Retreat to ensure robot is static for success condition
    # -------------------------------------------------------------------------- #
    retreat_pose = sapien.Pose([0, 0, 0.05]) * place_grasp_pose
    res = planner.move_to_pose_with_screw(retreat_pose)

    planner.close()
    return res

