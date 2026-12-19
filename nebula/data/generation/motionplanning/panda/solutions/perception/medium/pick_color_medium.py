import numpy as np
import sapien
from nebula.benchmarks.capabilities.perception.medium.pick_color_medium import PerceptionColorMediumEnv
from nebula.data.generation.motionplanning.panda.motionplanner import PandaArmMotionPlanningSolver
from nebula.data.generation.motionplanning.panda.utils import compute_grasp_info_by_obb, get_actor_obb

def PerceptionColorMediumSolution(env: PerceptionColorMediumEnv, seed=None, debug=False, vis=False):
    env.reset(seed=seed)
    planner = PandaArmMotionPlanningSolver(
        env, debug=debug, vis=vis,
        base_pose=env.unwrapped.agent.robot.pose,
        visualize_target_grasp_pose=vis, print_env_info=False,
    )
    FINGER_LENGTH = 0.025
    env = env.unwrapped
    target = env.target_cube

    obb = get_actor_obb(target)
    approaching = np.array([0, 0, -1])
    target_closing = env.agent.tcp.pose.to_transformation_matrix()[0, :3, 1].cpu().numpy()
    grasp_info = compute_grasp_info_by_obb(
        obb, approaching=approaching, target_closing=target_closing, depth=FINGER_LENGTH)
    closing = grasp_info["closing"]
    grasp_pose = env.agent.build_grasp_pose(approaching, closing, target.pose.sp.p)

    reach_pose = grasp_pose * sapien.Pose([0, 0, -0.05])
    planner.move_to_pose_with_screw(reach_pose)
    planner.move_to_pose_with_screw(grasp_pose)
    planner.close_gripper()

    lift_pose = sapien.Pose([0, 0, 0.1]) * grasp_pose
    res = planner.move_to_pose_with_screw(lift_pose)
    planner.close()
    return res
