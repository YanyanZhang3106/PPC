import numpy as np
import sapien
from nebula.benchmarks.capabilities.dynamic.easy.press_button import DynamicPressButtonEasyEnv
from nebula.data.generation.motionplanning.xarm6.motionplanner import XArmMotionPlanningSolver

def DynamicPressButtonEasySolution(env: DynamicPressButtonEasyEnv, seed=None, debug=False, vis=False):
    env.reset(seed=seed)
    planner = XArmMotionPlanningSolver(
        env, debug=debug, vis=vis,
        base_pose=env.unwrapped.agent.robot.pose,
        visualize_target_grasp_pose=vis, print_env_info=False)
    env_u = env.unwrapped

    tcp_q = env_u.agent.tcp.pose.q
    if hasattr(tcp_q, 'cpu'): tcp_q = tcp_q.cpu().numpy()
    if tcp_q.ndim > 1: tcp_q = tcp_q[0]

    btn_pos = env_u._get_button_pos()
    if hasattr(btn_pos, 'cpu'): btn_pos = btn_pos.cpu().numpy()
    if btn_pos.ndim > 1: btn_pos = btn_pos[0]

    # Phase 1: Move above button and hover
    approach_p = btn_pos.copy()
    approach_p[2] += 0.10
    planner.move_to_pose_with_screw(sapien.Pose(approach_p, tcp_q))

    # Phase 2: Wait for button to become active (green light)
    qpos_arm = planner.robot.get_qpos()[0, :6].cpu().numpy()
    gripper = planner._gripper_action()
    while not env_u._button_active:
        action = np.hstack([qpos_arm, gripper])
        env.step(action)
        planner.elapsed_steps += 1

    # Phase 3: Button is now active — descend to press
    press_p = btn_pos.copy()
    press_p[2] += 0.02
    res = planner.move_to_pose_with_screw(sapien.Pose(press_p, tcp_q))

    # Close gripper at press position
    planner.close_gripper()

    # Phase 4: Retract
    planner.move_to_pose_with_screw(sapien.Pose(approach_p, tcp_q))
    planner.close()
    return res
