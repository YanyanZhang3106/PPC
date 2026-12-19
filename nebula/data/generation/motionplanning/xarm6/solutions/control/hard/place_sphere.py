import numpy as np
import sapien
import torch

from nebula.benchmarks.capabilities.control.hard.place_sphere import ControlPlaceSphereHardEnv
from nebula.data.generation.motionplanning.panda.utils import compute_grasp_info_by_obb, get_actor_obb
from nebula.data.generation.motionplanning.xarm6.motionplanner import XArmMotionPlanningSolver


def _np_pos(pose_or_actor):
    p = pose_or_actor.pose.p if hasattr(pose_or_actor, "pose") else pose_or_actor.p
    if hasattr(p, "cpu"):
        p = p.cpu().numpy()
    if getattr(p, "ndim", 1) == 2:
        p = p[0]
    return np.asarray(p).flatten()[:3]


def _elapsed_steps_of(env_like):
    visited = set()
    cur = env_like
    while cur is not None and id(cur) not in visited:
        visited.add(id(cur))
        for attr in ("_elapsed_steps", "elapsed_steps"):
            if hasattr(cur, attr):
                try:
                    return int(getattr(cur, attr))
                except Exception:
                    pass
        cur = getattr(cur, "env", None)
    return 0


def ControlPlaceSphereHardSolution(env: ControlPlaceSphereHardEnv, seed=None, debug=False, vis=False):
    """Pick sphere and place it onto the bin center (hard: smaller bin and random bin position)."""
    outer_env = env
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
    env_u = env.unwrapped
    sphere = env_u.obj
    bin_target = env_u.bin

    try:
        obb = get_actor_obb(sphere)
        approaching = np.array([0, 0, -1])
        target_closing = env_u.agent.tcp.pose.to_transformation_matrix()[0, :3, 1].cpu().numpy()
        grasp_info = compute_grasp_info_by_obb(
            obb,
            approaching=approaching,
            target_closing=target_closing,
            depth=FINGER_LENGTH,
        )
        closing = grasp_info["closing"]
        sphere_pos = _np_pos(sphere)
        grasp_pose = env_u.agent.build_grasp_pose(approaching, closing, sphere_pos)

        reach_pose = grasp_pose * sapien.Pose([0, 0, -0.08])
        if planner.move_to_pose_with_screw(reach_pose) == -1:
            planner.close()
            return [{"success": torch.tensor(False), "elapsed_steps": torch.tensor(_elapsed_steps_of(outer_env))}]

        if planner.move_to_pose_with_screw(grasp_pose) == -1:
            planner.close()
            return [{"success": torch.tensor(False), "elapsed_steps": torch.tensor(_elapsed_steps_of(outer_env))}]
        planner.close_gripper()

        lift_pose = sapien.Pose([0, 0, 0.13]) * grasp_pose
        if planner.move_to_pose_with_screw(lift_pose) == -1:
            planner.close()
            return [{"success": torch.tensor(False), "elapsed_steps": torch.tensor(_elapsed_steps_of(outer_env))}]

        bin_pos = _np_pos(bin_target)
        bin_height = float(env_u.block_half_size[0])
        sphere_radius = float(env_u.radius)

        reach_position = bin_pos.copy()
        reach_position[2] += bin_height + sphere_radius + 0.05
        reach_pose = sapien.Pose(reach_position, grasp_pose.q)
        if planner.move_to_pose_with_screw(reach_pose) == -1:
            planner.close()
            return [{"success": torch.tensor(False), "elapsed_steps": torch.tensor(_elapsed_steps_of(outer_env))}]

        place_position = bin_pos.copy()
        place_position[2] += bin_height + sphere_radius
        place_pose = sapien.Pose(place_position, grasp_pose.q)
        if planner.move_to_pose_with_screw(place_pose) == -1:
            planner.close()
            return [{"success": torch.tensor(False), "elapsed_steps": torch.tensor(_elapsed_steps_of(outer_env))}]
        planner.open_gripper()

        planner.close()
        eval_info = env_u.evaluate()
        success = eval_info["success"]
        if not isinstance(success, torch.Tensor):
            success = torch.tensor(success)
        return [{"success": success, "elapsed_steps": torch.tensor(_elapsed_steps_of(outer_env))}]
    except Exception as e:
        print(f"ControlPlaceSphereHardSolution error: {e}")
        import traceback
        traceback.print_exc()
        try:
            planner.close()
        except Exception:
            pass
        return [{"success": torch.tensor(False), "elapsed_steps": torch.tensor(_elapsed_steps_of(outer_env))}]
