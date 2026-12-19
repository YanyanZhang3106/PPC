import numpy as np
import sapien
from transforms3d.euler import euler2quat

from nebula.benchmarks.capabilities.control.hard.stack_cube import ControlStackCubeHardEnv
from nebula.data.generation.motionplanning.panda.motionplanner import PandaArmMotionPlanningSolver
from nebula.data.generation.motionplanning.panda.utils import compute_grasp_info_by_obb, get_actor_obb

def ControlStackCubeHardSolution(env: ControlStackCubeHardEnv, seed=None, debug=False, vis=False):
    """
    Motion planning solution for Control-StackCube-Hard task.
    
    Task: Place red cube next to green cube, stack blue cube on top of both, and place purple cube next to the arrangement.
    
    Steps:
    Stage 1: Place red cube next to green cube
    Stage 2: Stack blue cube on top of both red and green cubes
    Stage 3: Place purple cube next to the arrangement
    """
    env.reset(seed=seed, options={"task_instruction": "Place the red cube next to the green cube, stack the blue cube on top of both red and green cubes, and place the purple cube next to the arrangement"})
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

    # Get the cube objects
    red_cube = env.cubeA    # Red cube (needs to be moved next to green)
    green_cube = env.cubeB  # Green cube (stationary reference)
    blue_cube = env.cubeC   # Blue cube (needs to be stacked on top)
    purple_cube = env.cubeD # Purple cube (needs to be placed next to arrangement)

    # Helper function to convert position to numpy
    def to_np_pos(pos):
        if hasattr(pos, 'cpu'):
            pos = pos.cpu().numpy()
        if pos.ndim > 1:
            pos = pos[0]
        return pos

    # ========================================================================== #
    # STAGE 1: Pick up red cube and place next to green cube
    # ========================================================================== #
    
    # -------------------------------------------------------------------------- #
    # Phase 1.1: Grasp red cube
    # -------------------------------------------------------------------------- #
    obb_red = get_actor_obb(red_cube)
    approaching = np.array([0, 0, -1])  # Approach from above
    target_closing = env.agent.tcp.pose.to_transformation_matrix()[0, :3, 1].cpu().numpy()
    
    grasp_info_red = compute_grasp_info_by_obb(
        obb_red,
        approaching=approaching,
        target_closing=target_closing,
        depth=FINGER_LENGTH,
    )
    closing, center = grasp_info_red["closing"], grasp_info_red["center"]
    red_pos = to_np_pos(red_cube.pose.sp.p)
    red_grasp_pose = env.agent.build_grasp_pose(approaching, closing, red_pos)

    # Reach red cube
    reach_pose_red = red_grasp_pose * sapien.Pose([0, 0, -0.05])
    planner.move_to_pose_with_screw(reach_pose_red)
    
    # Grasp red cube
    planner.move_to_pose_with_screw(red_grasp_pose)
    planner.close_gripper()

    # Lift red cube
    lift_pose_red = sapien.Pose([0, 0, 0.08]) * red_grasp_pose
    planner.move_to_pose_with_screw(lift_pose_red)

    # -------------------------------------------------------------------------- #
    # Phase 1.2: Place red cube next to green cube
    # -------------------------------------------------------------------------- #
    # Calculate position next to green cube
    green_pos = to_np_pos(green_cube.pose.sp.p)
    cube_size = 0.04  # 2 * half_size (0.02)
    
    # Place red cube adjacent to green cube (slightly offset to avoid collision)
    red_target_pos = green_pos.copy()
    red_target_pos[0] -= (cube_size + 0.005)  # Place to the left of green cube with small gap
    red_target_pos[2] = 0.02  # On the table surface (cube half height)
    
    red_place_pose = sapien.Pose(red_target_pos, red_grasp_pose.q)
    planner.move_to_pose_with_screw(red_place_pose)

    # Place red cube
    planner.open_gripper()

    # ========================================================================== #
    # STAGE 2: Pick up blue cube and stack on top of red and green cubes
    # ========================================================================== #

    # Move to a stable position first
    safe_position = np.array([0.0, 0.0, 0.2])  # High and centered
    safe_pose = sapien.Pose(safe_position, red_grasp_pose.q)
    planner.move_to_pose_with_screw(safe_pose)
    
    # -------------------------------------------------------------------------- #
    # Phase 2.1: Grasp blue cube
    # -------------------------------------------------------------------------- #
    obb_blue = get_actor_obb(blue_cube)
    grasp_info_blue = compute_grasp_info_by_obb(
        obb_blue,
        approaching=approaching,
        target_closing=target_closing,
        depth=FINGER_LENGTH,
    )
    closing, center = grasp_info_blue["closing"], grasp_info_blue["center"]
    blue_pos = to_np_pos(blue_cube.pose.sp.p)
    blue_grasp_pose = env.agent.build_grasp_pose(approaching, closing, blue_pos)
    
    # Reach blue cube
    reach_pose_blue = blue_grasp_pose * sapien.Pose([0, 0, -0.05])
    planner.move_to_pose_with_screw(reach_pose_blue)
    
    # Grasp blue cube
    planner.move_to_pose_with_screw(blue_grasp_pose)
    planner.close_gripper()

    # Lift blue cube
    lift_pose_blue = sapien.Pose([0, 0, 0.12]) * blue_grasp_pose  # Higher lift to clear other cubes
    planner.move_to_pose_with_screw(lift_pose_blue)

    # -------------------------------------------------------------------------- #
    # Phase 2.2: Stack blue cube on top of red and green cubes
    # -------------------------------------------------------------------------- #
    # Calculate stacking position - center point between red and green cubes, elevated
    current_red_pos = to_np_pos(red_cube.pose.sp.p)
    current_green_pos = to_np_pos(green_cube.pose.sp.p)
    
    # Position blue cube so it's on top of both red and green cubes
    stack_pos = np.zeros(3)
    stack_pos[0] = (current_red_pos[0] + current_green_pos[0]) / 2.0  # Center between cubes
    stack_pos[1] = (current_red_pos[1] + current_green_pos[1]) / 2.0  # Center between cubes
    stack_pos[2] = 0.06  # Height: table + cube height + blue cube half height (0.02 + 0.02 + 0.02)
    
    # Approach position (slightly higher for safety)
    approach_pos = stack_pos.copy()
    approach_pos[2] += 0.03  # 3cm above final position
    
    approach_pose = sapien.Pose(approach_pos, blue_grasp_pose.q)
    planner.move_to_pose_with_screw(approach_pose)

    # Lower to final stacking position
    stack_pose = sapien.Pose(stack_pos, blue_grasp_pose.q)
    planner.move_to_pose_with_screw(stack_pose)

    # Place blue cube on stack
    planner.open_gripper()

    # ========================================================================== #
    # STAGE 3: Pick up purple cube and place next to the arrangement
    # ========================================================================== #

    # Move to a stable position first
    planner.move_to_pose_with_screw(safe_pose)
    
    # -------------------------------------------------------------------------- #
    # Phase 3.1: Grasp purple cube
    # -------------------------------------------------------------------------- #
    obb_purple = get_actor_obb(purple_cube)
    grasp_info_purple = compute_grasp_info_by_obb(
        obb_purple,
        approaching=approaching,
        target_closing=target_closing,
        depth=FINGER_LENGTH,
    )
    closing, center = grasp_info_purple["closing"], grasp_info_purple["center"]
    purple_pos = to_np_pos(purple_cube.pose.sp.p)
    purple_grasp_pose = env.agent.build_grasp_pose(approaching, closing, purple_pos)
    
    # Reach purple cube
    reach_pose_purple = purple_grasp_pose * sapien.Pose([0, 0, -0.05])
    planner.move_to_pose_with_screw(reach_pose_purple)
    
    # Grasp purple cube
    planner.move_to_pose_with_screw(purple_grasp_pose)
    planner.close_gripper()

    # Lift purple cube
    lift_pose_purple = sapien.Pose([0, 0, 0.08]) * purple_grasp_pose
    planner.move_to_pose_with_screw(lift_pose_purple)

    # -------------------------------------------------------------------------- #
    # Phase 3.2: Place purple cube next to the arrangement (next to red cube)
    # -------------------------------------------------------------------------- #
    # Place purple cube next to red cube (on the left side)
    purple_target_pos = current_red_pos.copy()
    purple_target_pos[0] -= (cube_size + 0.005)  # Place to the left of red cube with small gap
    purple_target_pos[2] = 0.02  # On the table surface
    
    purple_place_pose = sapien.Pose(purple_target_pos, purple_grasp_pose.q)
    planner.move_to_pose_with_screw(purple_place_pose)

    # Place purple cube
    res = planner.open_gripper()
    planner.close()
    return res

