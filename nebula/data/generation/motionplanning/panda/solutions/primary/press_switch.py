import numpy as np
import sapien
import torch

from nebula.benchmarks.primary.press_switch import PrimaryPressSwitchEnv
from nebula.data.generation.motionplanning.panda.motionplanner import PandaArmMotionPlanningSolver

# ------------------------ helper functions ------------------------ #

def _np_pose_p(actor):
    """Return actor position as numpy (3,) handling optional batch dimension."""
    p = actor.pose.p
    if hasattr(p, "cpu"):
        p = p.cpu().numpy()
    if getattr(p, "ndim", 1) == 2:
        p = p[0]
    return p

def _to_np_quat(q):
    """Return (x,y,z,w) quaternion in numpy from a SAPIEN/torch pose quaternion."""
    if hasattr(q, "cpu"):
        q = q.cpu().numpy()
    if getattr(q, "ndim", 1) == 2:
        q = q[0]
    return q

def _approach_press_and_retract(planner, tcp_q, target_p,
                                approach_dz=0.12,
                                press_depths=(0.08, 0.05, 0.03),
                                hold_steps=(6, 6, 6),
                                retract_dz=0.12):
    """
    Move above target, descend by stages to ensure distance threshold is met,
    hold briefly, then retract.
    """
    # approach above the switch
    approach_p = target_p + np.array([0.0, 0.0, approach_dz], dtype=np.float32)
    approach_pose = sapien.Pose(approach_p, tcp_q)
    res = planner.move_to_pose_with_screw(approach_pose)
    if res == -1:
        return -1

    # staged press: progressively lower z
    for dz, settle in zip(press_depths, hold_steps):
        press_p = target_p + np.array([0.0, 0.0, dz], dtype=np.float32)
        press_pose = sapien.Pose(press_p, tcp_q)
        res = planner.move_to_pose_with_screw(press_pose)
        if res == -1:
            return -1
        # small settle to allow the env to register proximity
        for _ in range(int(max(1, settle))):
            # zero-action step via tiny no-op motion; planner has no direct sleep/settle,
            # but issuing the same pose again keeps controller running a few steps.
            res2 = planner.move_to_pose_with_screw(press_pose)
            if res2 == -1:
                return -1

    # retract
    retract_pose = sapien.Pose(target_p + np.array([0.0, 0.0, retract_dz], dtype=np.float32), tcp_q)
    res = planner.move_to_pose_with_screw(retract_pose)
    return res

# --------------------------- main solution -------------------------- #

def PrimaryPressSwitchSolution(env: PrimaryPressSwitchEnv, seed=None, debug=False, vis=False):
    """
    Press the switch quickly:
    1) Read switch position
    2) Move above it, descend in stages, hold briefly, retract
    
    Uses current TCP orientation (more likely to be reachable) and staged approach
    to ensure the distance threshold is met reliably.
    """
    env.reset(seed=seed)
    planner = PandaArmMotionPlanningSolver(
        env,
        debug=debug,
        vis=vis,
        base_pose=env.unwrapped.agent.robot.pose,
        visualize_target_grasp_pose=vis,
        print_env_info=False,
    )

    env_u = env.unwrapped
    
    # Use current TCP orientation (more likely to be reachable than fixed orientation)
    # This avoids "screw plan failed" errors from trying to reach unreachable orientations
    tcp_q = _to_np_quat(env_u.agent.tcp.pose.q)
    
    # Read switch position (numpy, shape (3,))
    switch_p = _np_pose_p(env_u.switch)
    
    # Execute staged approach/press/retract
    # The environment uses distance threshold (0.05) to detect "press",
    # so staged depths ensure we cross within the threshold safely.
    res = _approach_press_and_retract(
        planner,
        tcp_q=tcp_q,
        target_p=switch_p,
        approach_dz=0.12,  # Approach 12cm above switch
        press_depths=(0.08, 0.05, 0.03),  # Progressively lower to ensure threshold is met
        hold_steps=(6, 6, 6),  # Hold at each depth to allow environment to register
        retract_dz=0.12,  # Retract 12cm after pressing
    )
    
    planner.close()
    return res

