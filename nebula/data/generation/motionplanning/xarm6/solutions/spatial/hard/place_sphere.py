import numpy as np
import sapien
from nebula.benchmarks.capabilities.spatial.hard.place_sphere import SpatialPlaceSphereHardEnv
from nebula.data.generation.motionplanning.xarm6.motionplanner import XArmMotionPlanningSolver


def SpatialPlaceSphereHardSolution(env: SpatialPlaceSphereHardEnv, seed=None, debug=False, vis=False):
    env.reset(seed=seed)
    planner = XArmMotionPlanningSolver(
        env, debug=debug, vis=vis,
        base_pose=env.unwrapped.agent.robot.pose,
        visualize_target_grasp_pose=vis, print_env_info=False)
    FINGER_LENGTH = 0.025
    env = env.unwrapped
    sphere = env.obj

    approaching = np.array([0, 0, -1])
    target_closing = env.agent.tcp.pose.to_transformation_matrix()[0, :3, 1].cpu().numpy()
    closing = target_closing - (approaching @ target_closing) * approaching
    closing = closing / np.linalg.norm(closing)
    grasp_pose = env.agent.build_grasp_pose(approaching, closing, sphere.pose.sp.p)

    planner.move_to_pose_with_screw(grasp_pose * sapien.Pose([0, 0, -0.08]))
    planner.move_to_pose_with_screw(grasp_pose)
    planner.close_gripper()
    planner.move_to_pose_with_screw(sapien.Pose([0, 0, 0.08]) * grasp_pose)

    # Place into container
    c_pos = env.container.pose.sp.p
    if hasattr(c_pos, 'cpu'): c_pos = c_pos.cpu().numpy()
    if c_pos.ndim > 1: c_pos = c_pos[0]
    place_z = env.container_floor_thickness + env.sphere_radius

    reach_pos = c_pos.copy()
    reach_pos[2] = place_z + 0.04
    planner.move_to_pose_with_screw(sapien.Pose(reach_pos, grasp_pose.q))

    place_pos = c_pos.copy()
    place_pos[2] = place_z
    planner.move_to_pose_with_screw(sapien.Pose(place_pos, grasp_pose.q))

    res = planner.open_gripper()
    planner.close()
    return res
