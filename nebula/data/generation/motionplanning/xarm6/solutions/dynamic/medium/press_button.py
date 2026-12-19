import numpy as np
import sapien
from nebula.benchmarks.capabilities.dynamic.medium.press_button import DynamicPressButtonMediumEnv
from nebula.data.generation.motionplanning.xarm6.motionplanner import XArmMotionPlanningSolver, NUM_ARM_JOINTS, OPEN, CLOSED

def DynamicPressButtonMediumSolution(env: DynamicPressButtonMediumEnv, seed=None, debug=False, vis=False):
    """
    1. Use motion planner to move above button
    2. Then step-by-step: light ON → lower qpos incrementally, light OFF → raise back
    """
    env.reset(seed=seed)
    planner = XArmMotionPlanningSolver(
        env, debug=debug, vis=vis,
        base_pose=env.unwrapped.agent.robot.pose,
        visualize_target_grasp_pose=vis, print_env_info=False)
    env_u = env.unwrapped

    btn_pos = env_u._get_button_pos()
    if hasattr(btn_pos, 'cpu'): btn_pos = btn_pos.cpu().numpy()
    if btn_pos.ndim > 1: btn_pos = btn_pos[0]

    tcp_q = env_u.agent.tcp.pose.q
    if hasattr(tcp_q, 'cpu'): tcp_q = tcp_q.cpu().numpy()
    if tcp_q.ndim > 1: tcp_q = tcp_q[0]

    # Step 1: Move above button using motion planner (one-time)
    hover_pos = btn_pos.copy()
    hover_pos[2] = 0.10
    planner.move_to_pose_with_screw(sapien.Pose(hover_pos, tcp_q))

    # Record arm qpos at hover position (this is our "up" state)
    hover_qpos = env_u.agent.robot.get_qpos()[0, :NUM_ARM_JOINTS].cpu().numpy().copy()

    # Plan to press position to get the "down" qpos target
    press_pos = btn_pos.copy()
    press_pos[2] = 0.02
    press_result = planner.move_to_pose_with_screw(sapien.Pose(press_pos, tcp_q), dry_run=True)
    if press_result == -1:
        planner.close()
        return [{"success": env_u.evaluate()["success"], "elapsed_steps": planner.elapsed_steps}]
    press_qpos = press_result["position"][-1][:NUM_ARM_JOINTS].copy()

    # Now go back to hover
    planner.move_to_pose_with_screw(sapien.Pose(hover_pos, tcp_q))
    hover_qpos = env_u.agent.robot.get_qpos()[0, :NUM_ARM_JOINTS].cpu().numpy().copy()

    # Phase 1: Step-by-step descent (gripper stays open)
    # Light ON → descend, Light OFF → retract
    n_gripper = len(env_u.agent.robot.get_qpos()[0]) - NUM_ARM_JOINTS
    gripper_open = np.full(n_gripper, OPEN)

    t = 0.0           # arm interpolation: 0=hover, 1=press
    t_step = 0.05     # descend 5% per step
    t_retract = 0.15  # retract 15% per step (faster retract)

    for _ in range(250):
        if env_u._pressed_during_window:
            break

        if env_u._button_active:
            t = min(t + t_step, 1.0)
        else:
            t = max(t - t_retract, 0.0)

        target_qpos = hover_qpos * (1 - t) + press_qpos * t
        action = np.hstack([target_qpos, gripper_open])
        env.step(action)
        planner.elapsed_steps += 1

    # Phase 2: Close gripper step-by-step, gated on light state
    # Hold arm at press position; only close gripper when light ON
    g = 0.0
    g_step = 0.15  # close gripper ~7 steps

    for _ in range(100):
        if g >= 1.0:
            break

        if env_u._button_active:
            g = min(g + g_step, 1.0)
        # Light OFF → pause gripper (g stays)

        gripper_val = OPEN * (1 - g) + CLOSED * g
        action = np.hstack([press_qpos, np.full(n_gripper, gripper_val)])
        env.step(action)
        planner.elapsed_steps += 1

    planner.close()
    return [{"success": env_u.evaluate()["success"],
             "elapsed_steps": planner.elapsed_steps}]
