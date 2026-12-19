"""MoveBench tasks and evaluation protocol.

MoveBench evaluates tabletop picking of an object that moves while the robot
acts.  Every episode draws one of nine YCB objects and the robot is told to
"Pick up the <object>."  The tasks differ in how the object moves:

==================  ==========================================================
Static              the object does not move
Moving-*            constant velocity, three speed tiers
Accelerating-*      constant acceleration from a low initial speed, three tiers
RandomWalk          constant speed, direction resampled at random times
StopAndGo           alternates between uniform motion and rest
Teleport            jumps discontinuously to new positions
==================  ==========================================================

The environments are implemented in ``nebula/benchmarks/movebench``.
"""
from __future__ import annotations

# Task name -> registered environment id.
TASKS = {
    "Static": "MoveBench-PickStaticYCBRandom-v0",
    "Moving-Easy": "MoveBench-PickMovingYCBEasyRandom-v0",
    "Moving-Medium": "MoveBench-PickMovingYCBMediumRandom-v0",
    "Moving-Hard": "MoveBench-PickMovingYCBHardRandom-v0",
    "Accelerating-Easy": "MoveBench-PickAcceleratingYCBEasyRandom-v0",
    "Accelerating-Medium": "MoveBench-PickAcceleratingYCBMediumRandom-v0",
    "Accelerating-Hard": "MoveBench-PickAcceleratingYCBHardRandom-v0",
    "RandomWalk": "MoveBench-PickRandomWalkYCBRandom-v0",
    "StopAndGo": "MoveBench-PickStopAndGoYCBRandom-v0",
    "Teleport": "MoveBench-PickTeleportingYCBRandom-v0",
}

DYNAMIC_TASKS = [name for name in TASKS if name != "Static"]

TASK_GROUPS = {
    "all": list(TASKS),
    "dynamic": DYNAMIC_TASKS,
    "static": ["Static"],
    "moving": ["Moving-Easy", "Moving-Medium", "Moving-Hard"],
    "accelerating": ["Accelerating-Easy", "Accelerating-Medium", "Accelerating-Hard"],
    "irregular": ["RandomWalk", "StopAndGo", "Teleport"],
}

# Evaluation protocol.
NUM_EPISODES = 100        # seeds 0..99
MAX_EPISODE_STEPS = 200   # 10 s at 20 Hz
LIFT_HEIGHT = 0.03        # metres the object must be lifted for success
CONTROL_DT = 0.05         # seconds per control step

ENV_KWARGS = {
    "obs_mode": "rgb+depth+segmentation",
    "control_mode": "pd_ee_delta_pose",
    "render_mode": "sensors",
    "robot_uids": "xarm6_with_gripper",
    "sensor_configs": {"shader_pack": "default"},
    "human_render_camera_configs": {"shader_pack": "default"},
    "viewer_camera_configs": {"shader_pack": "default"},
    "sim_backend": "auto",
    "reconfiguration_freq": 1,
}


def resolve_tasks(names: list[str]) -> list[str]:
    """Expand task names and group names (``dynamic``, ``moving``, ...) to task names."""
    tasks: list[str] = []
    for name in names:
        if name in TASK_GROUPS:
            tasks.extend(TASK_GROUPS[name])
        elif name in TASKS:
            tasks.append(name)
        else:
            raise KeyError(
                f"unknown task {name!r}; choose from {list(TASKS)} or {list(TASK_GROUPS)}")
    return list(dict.fromkeys(tasks))


def make_env(task: str, lift_height: float = LIFT_HEIGHT):
    """Create the environment of a MoveBench task."""
    import gymnasium as gym
    import nebula.benchmarks  # noqa: F401  (registers the environments)

    return gym.make(TASKS[task], **ENV_KWARGS, lift_height=float(lift_height))
