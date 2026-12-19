import numpy as np
import sapien
import torch
from transforms3d.euler import euler2quat

from nebula.benchmarks.capabilities.control.easy.place_sphere import ControlPlaceSphereEasyEnv
from nebula.data.generation.motionplanning.xarm6.motionplanner import XArmMotionPlanningSolver
from nebula.data.generation.motionplanning.panda.utils import compute_grasp_info_by_obb, get_actor_obb


def _np_pos(pose_or_actor):
    """Return position as numpy (3,) from pose.p or actor.pose.p, handling batch/tensor."""
    p = pose_or_actor.pose.p if hasattr(pose_or_actor, "pose") else pose_or_actor.p
    if hasattr(p, "cpu"):
        p = p.cpu().numpy()
    if getattr(p, "ndim", 1) == 2:
        p = p[0]
    return np.asarray(p).flatten()[:3]


def _elapsed_steps_of(env_like):
    """Best-effort to read elapsed steps from possibly wrapped env."""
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


def ControlEasyPlaceSphereSolution(env: ControlPlaceSphereEasyEnv, seed=None, debug=False, vis=False):
    """Pick up the blue sphere and place it into the bin."""
    outer_env = env
    env.reset(seed=seed, options={"task_instruction": "Pick up the blue sphere and place it into the bin"})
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

        # Reach above sphere
        reach_pose = grasp_pose * sapien.Pose([0, 0, -0.08])
        res = planner.move_to_pose_with_screw(reach_pose)
        if res == -1:
            planner.close()
            return -1

        # Grasp
        res = planner.move_to_pose_with_screw(grasp_pose)
        if res == -1:
            planner.close()
            return -1
        planner.close_gripper()

        # Lift
        lift_pose = sapien.Pose([0, 0, 0.13]) * grasp_pose
        res = planner.move_to_pose_with_screw(lift_pose)
        if res == -1:
            planner.close()
            return -1

        # Reach above bin
        bin_pos = _np_pos(bin_target)
        bin_height = 0.01
        clearance = 0.04
        reach_position = bin_pos.copy()
        reach_position[2] += bin_height + clearance
        reach_pose = sapien.Pose(reach_position, grasp_pose.q)
        res = planner.move_to_pose_with_screw(reach_pose)
        if res == -1:
            planner.close()
            return -1

        # Place in bin
        planner.open_gripper()

        planner.close()
        eval_info = env_u.evaluate()
        success = eval_info["success"]
        if isinstance(success, torch.Tensor):
            success = success
        else:
            success = torch.tensor(success)
        return [{"success": success, "elapsed_steps": torch.tensor(_elapsed_steps_of(outer_env))}]
    except Exception as e:
        print(f"ControlEasyPlaceSphereSolution error: {e}")
        import traceback
        traceback.print_exc()
        try:
            planner.close()
        except Exception:
            pass
        return [{"success": torch.tensor(False), "elapsed_steps": torch.tensor(_elapsed_steps_of(outer_env))}]

