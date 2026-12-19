import numpy as np
import sapien
import torch
from transforms3d.euler import euler2quat

from nebula.benchmarks.capabilities.control.easy.stack_cube import ControlStackCubeEasyEnv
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


def ControlStackCubeEasySolution(env: ControlStackCubeEasyEnv, seed=None, debug=False, vis=False):
    """Pick up the red cube (cubeA) and stack it on top of the green cube (cubeB)."""
    outer_env = env
    env.reset(seed=seed, options={"task_instruction": "Stack the red cube on top of the green cube"})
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
    cubeA = env_u.cubeA
    cubeB = env_u.cubeB

    try:
        obb = get_actor_obb(cubeA)
        approaching = np.array([0, 0, -1])
        target_closing = env_u.agent.tcp.pose.to_transformation_matrix()[0, :3, 1].cpu().numpy()
        grasp_info = compute_grasp_info_by_obb(
            obb,
            approaching=approaching,
            target_closing=target_closing,
            depth=FINGER_LENGTH,
        )
        closing = grasp_info["closing"]
        cubeA_pos = _np_pos(cubeA)
        grasp_pose = env_u.agent.build_grasp_pose(approaching, closing, cubeA_pos)

        # Reach above red cube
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

        # Reach above green cube (cubeB)
        reach_position = _np_pos(cubeB)
        reach_position[2] += 0.07  # above cubeB top
        reach_pose = sapien.Pose(reach_position, grasp_pose.q)
        res = planner.move_to_pose_with_screw(reach_pose)
        if res == -1:
            planner.close()
            return -1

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
        print(f"ControlStackCubeEasySolution error: {e}")
        import traceback
        traceback.print_exc()
        try:
            planner.close()
        except Exception:
            pass
        return [{"success": torch.tensor(False), "elapsed_steps": torch.tensor(_elapsed_steps_of(outer_env))}]

