import numpy as np
import sapien
from nebula.benchmarks.capabilities.dynamic.hard.place_sphere import DynamicPlaceSphereHardEnv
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

def DynamicPlaceSphereHardSolution(env: DynamicPlaceSphereHardEnv, seed=None, debug=False, vis=False):
    env.reset(seed=seed)
    planner = PandaArmMotionPlanningSolver(
        env, debug=debug, vis=vis,
        base_pose=env.unwrapped.agent.robot.pose,
        visualize_target_grasp_pose=vis, print_env_info=False)
    FINGER_LENGTH = 0.025
    max_steps = getattr(getattr(env, 'spec', None), 'max_episode_steps', None) or 200
    env_u = env.unwrapped
    sphere = env_u.obj
    bin_actor = env_u.bin
    bin_height = env_u.block_half_size[0]
    sphere_r = env_u.radius
    hover_z = bin_height + sphere_r + 0.01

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

    # --- Phase 2a: Move horizontally to above bin ---
    tcp_now = _get_tcp(env_u)
    bin_pos = _get_pos_np(bin_actor)
    horiz_target = bin_pos.copy()
    horiz_target[2] = tcp_now[2]
    planner.move_to_pose_with_screw(sapien.Pose(horiz_target, grasp_pose.q))

    # Check if bin teleported during horizontal move; if so, redo horizontal
    bin_pos = _get_pos_np(bin_actor)
    tcp_now = _get_tcp(env_u)
    if np.linalg.norm(tcp_now[:2] - bin_pos[:2]) > 0.02:
        horiz_target = bin_pos.copy()
        horiz_target[2] = tcp_now[2]
        planner.move_to_pose_with_screw(sapien.Pose(horiz_target, grasp_pose.q))

    # --- Phase 2b: Descend to hover height ---
    bin_pos = _get_pos_np(bin_actor)
    desc_target = bin_pos.copy()
    desc_target[2] = hover_z
    planner.move_to_pose_with_screw(sapien.Pose(desc_target, grasp_pose.q))

    # --- Phase 3: Place into bin ---
    bin_pos = _get_pos_np(bin_actor)
    place_pos = bin_pos.copy()
    place_pos[2] = bin_height + sphere_r
    planner.move_to_pose_with_screw(sapien.Pose(place_pos, grasp_pose.q))

    planner.open_gripper()

    # Dynamic wait: use remaining steps for sphere to settle, stop early on success
    qpos = planner.robot.get_qpos()[0, :-2].cpu().numpy()
    remaining = max(0, max_steps - planner.elapsed_steps)
    for _ in range(remaining):
        action = np.hstack([qpos, planner.gripper_state])
        res = env.step(action)
        planner.elapsed_steps += 1
        if res[-1]["success"].item():
            break

    planner.close()
    return res
