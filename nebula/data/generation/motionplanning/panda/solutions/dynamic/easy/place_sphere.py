import numpy as np
import sapien
from nebula.benchmarks.capabilities.dynamic.easy.place_sphere import DynamicPlaceSphereEasyEnv
from nebula.data.generation.motionplanning.panda.motionplanner import PandaArmMotionPlanningSolver
from nebula.data.generation.motionplanning.panda.utils import compute_grasp_info_by_obb, get_actor_obb

def _get_pos_np(actor):
    p = actor.pose.sp.p
    if hasattr(p, 'cpu'): p = p.cpu().numpy()
    if p.ndim > 1: p = p[0]
    return p.copy()

def _get_tcp(env_u):
    p = env_u.agent.tcp.pose.p
    if hasattr(p, 'cpu'): p = p.cpu().numpy()
    if p.ndim > 1: p = p[0]
    return p.copy()

def _predict_bin_pos(current_pos, velocity, steps_ahead, control_freq=20.0):
    dt = steps_ahead / control_freq
    predicted = current_pos + velocity * dt
    predicted[0] = np.clip(predicted[0], -0.15, 0.15)
    predicted[1] = np.clip(predicted[1], -0.15, 0.15)
    return predicted

def DynamicPlaceSphereEasySolution(env: DynamicPlaceSphereEasyEnv, seed=None, debug=False, vis=False):
    env.reset(seed=seed)
    planner = PandaArmMotionPlanningSolver(
        env, debug=debug, vis=vis,
        base_pose=env.unwrapped.agent.robot.pose,
        visualize_target_grasp_pose=vis, print_env_info=False)
    FINGER_LENGTH = 0.025
    GRIPPER_STEPS = 6
    env_u = env.unwrapped
    sphere = env_u.obj
    bin_actor = env_u.bin
    bin_vel = np.array(env_u._bin_velocity)  # [vx, vy, 0] m/s
    bin_speed = np.linalg.norm(bin_vel[:2])
    bin_height = env_u.block_half_size[0]
    sphere_r = env_u.radius
    hover_z = bin_height + sphere_r + 0.015

    # --- Phase 1: Grasp sphere ---
    obb = get_actor_obb(sphere)
    approaching = np.array([0, 0, -1])
    target_closing = env_u.agent.tcp.pose.to_transformation_matrix()[0, :3, 1].cpu().numpy()
    grasp_info = compute_grasp_info_by_obb(obb, approaching=approaching,
        target_closing=target_closing, depth=FINGER_LENGTH)
    closing = grasp_info["closing"]
    grasp_pose = env_u.agent.build_grasp_pose(approaching, closing, sphere.pose.sp.p)

    planner.move_to_pose_with_screw(grasp_pose * sapien.Pose([0, 0, -0.05]))
    planner.move_to_pose_with_screw(grasp_pose)
    planner.close_gripper()
    planner.move_to_pose_with_screw(sapien.Pose([0, 0, 0.1]) * grasp_pose)

    # --- Phase 2a: Move horizontally to above bin (keep current height) ---
    # Splitting reach into horizontal + vertical gives much better tracking
    tcp_now = _get_tcp(env_u)
    bin_pos_now = _get_pos_np(bin_actor)
    rough_target = _predict_bin_pos(bin_pos_now, bin_vel, 25)
    rough_target[2] = tcp_now[2]
    dry = planner.move_to_pose_with_screw(sapien.Pose(rough_target, grasp_pose.q), dry_run=True)
    if dry == -1: planner.close(); return dry
    horiz_steps = dry["position"].shape[0]
    horiz_target = _predict_bin_pos(bin_pos_now, bin_vel, horiz_steps)
    horiz_target[2] = tcp_now[2]
    planner.move_to_pose_with_screw(sapien.Pose(horiz_target, grasp_pose.q))

    # --- Phase 2b: Descend to hover height ---
    bin_pos_now = _get_pos_np(bin_actor)
    rough_target = _predict_bin_pos(bin_pos_now, bin_vel, 8)
    rough_target[2] = hover_z
    dry = planner.move_to_pose_with_screw(sapien.Pose(rough_target, grasp_pose.q), dry_run=True)
    if dry == -1: planner.close(); return dry
    desc_steps = dry["position"].shape[0]
    desc_target = _predict_bin_pos(bin_pos_now, bin_vel, desc_steps)
    desc_target[2] = hover_z
    planner.move_to_pose_with_screw(sapien.Pose(desc_target, grasp_pose.q))

    # --- Phase 3: Place into bin ---
    bin_pos_now = _get_pos_np(bin_actor)
    rough_target = _predict_bin_pos(bin_pos_now, bin_vel, 12)
    rough_target[2] = bin_height + sphere_r
    dry = planner.move_to_pose_with_screw(sapien.Pose(rough_target, grasp_pose.q), dry_run=True)
    if dry == -1: planner.close(); return dry
    place_steps = dry["position"].shape[0]
    place_target = _predict_bin_pos(bin_pos_now, bin_vel, place_steps + GRIPPER_STEPS)
    place_target[2] = bin_height + sphere_r
    planner.move_to_pose_with_screw(sapien.Pose(place_target, grasp_pose.q))

    res = planner.open_gripper()
    planner.close()
    return res
