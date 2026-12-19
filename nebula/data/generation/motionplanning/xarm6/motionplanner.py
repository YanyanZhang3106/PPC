import mplib
import numpy as np
import sapien
import trimesh

from nebula.core.embodiment.manipulator import BaseAgent
from nebula.core.simulation.engine import BaseEnv
from nebula.core.simulation.scene import NEBULAScene
from nebula.utils.structs.pose import to_sapien_pose

OPEN = 0       # G2 outer_knuckle at 0 = fingers open
CLOSED = 0.85  # G2 outer_knuckle at 0.85 = fingers closed

# Number of arm joints (excluding gripper joints)
NUM_ARM_JOINTS = 6


def _num_gripper_joints(agent):
    """Number of gripper joints (1 for drive_joint style, 6 for xarm6 style)."""
    return len(getattr(agent, "gripper_joint_names", [1]))


def _pose_to_xyzw(sapien_pose):
    """Convert sapien Pose to 7-array [x,y,z,qw,qx,qy,qz] for mplib (avoids mplib.Pose)."""
    p = np.asarray(sapien_pose.p).flatten()[:3]
    q = np.asarray(sapien_pose.q).flatten()[:4]
    return np.concatenate([p, q])


class XArmMotionPlanningSolver:
    def __init__(
        self,
        env: BaseEnv,
        debug: bool = False,
        vis: bool = True,
        base_pose: sapien.Pose = None,
        visualize_target_grasp_pose: bool = True,
        print_env_info: bool = True,
        joint_vel_limits=0.9,
        joint_acc_limits=0.9,
        max_steps=500,
    ):
        self.env = env
        self.base_env: BaseEnv = env.unwrapped
        self.env_agent: BaseAgent = self.base_env.agent
        self.robot = self.env_agent.robot
        self.joint_vel_limits = joint_vel_limits
        self.joint_acc_limits = joint_acc_limits
        self.max_steps = max_steps

        self.base_pose = to_sapien_pose(base_pose)

        self.planner = self.setup_planner()
        self.control_mode = self.base_env.control_mode

        self.debug = debug
        self.vis = vis
        self.print_env_info = print_env_info
        self.visualize_target_grasp_pose = visualize_target_grasp_pose
        self.gripper_state = OPEN
        self._num_gripper = _num_gripper_joints(self.env_agent)
        self.grasp_pose_visual = None
        if self.vis and self.visualize_target_grasp_pose:
            if "grasp_pose_visual" not in self.base_env.scene.actors:
                self.grasp_pose_visual = build_xarm_gripper_grasp_pose_visual(
                    self.base_env.scene
                )
            else:
                self.grasp_pose_visual = self.base_env.scene.actors["grasp_pose_visual"]
            self.grasp_pose_visual.set_pose(self.base_env.agent.tcp.pose)
        self.elapsed_steps = 0

        self.use_point_cloud = False
        self.collision_pts_changed = False
        self.all_collision_pts = None

    def render_wait(self):
        if not self.vis or not self.debug:
            return
        print("Press [c] to continue")
        viewer = self.base_env.render_human()
        while True:
            if viewer.window.key_down("c"):
                break
            self.base_env.render_human()

    def _get_arm_qpos(self):
        """Get only the arm joint positions (first 6), excluding gripper joints."""
        return self.robot.get_qpos().cpu().numpy()[0, :NUM_ARM_JOINTS]

    def _get_full_qpos(self):
        """Get full robot qpos (arm + gripper) for mplib planner start state."""
        return self.robot.get_qpos().cpu().numpy()[0].astype(np.float64)

    def setup_planner(self):
        link_names = [link.get_name() for link in self.robot.get_links()]
        joint_names = [joint.get_name() for joint in self.robot.get_active_joints()]
        planner = mplib.Planner(
            urdf=self.env_agent.urdf_path,
            srdf=self.env_agent.urdf_path.replace(".urdf", ".srdf"),
            user_link_names=link_names,
            user_joint_names=joint_names,
            move_group="eef",
            joint_vel_limits=np.ones(NUM_ARM_JOINTS) * self.joint_vel_limits,
            joint_acc_limits=np.ones(NUM_ARM_JOINTS) * self.joint_acc_limits,
        )
        planner.set_base_pose(_pose_to_xyzw(self.base_pose))
        return planner

    def _gripper_action(self):
        """Broadcast single gripper state to all gripper joints."""
        return np.full(self._num_gripper, self.gripper_state, dtype=np.float64)

    @staticmethod
    def _unwrap_qpos(goal_qpos, ref_qpos):
        """Unwrap each arm joint angle to be within pi of ref_qpos."""
        out = goal_qpos.copy()
        for j in range(NUM_ARM_JOINTS):
            diff = out[j] - ref_qpos[j]
            out[j] -= np.round(diff / (2 * np.pi)) * 2 * np.pi
        return out

    def _timed_out(self):
        return self.max_steps is not None and self.elapsed_steps >= self.max_steps

    def follow_path(self, result, refine_steps: int = 0):
        n_step = result["position"].shape[0]
        gripper = self._gripper_action()
        for i in range(n_step + refine_steps):
            if self._timed_out():
                return -1
            qpos = result["position"][min(i, n_step - 1)]
            if self.control_mode == "pd_joint_pos_vel":
                qvel = result["velocity"][min(i, n_step - 1)]
                action = np.hstack([qpos, qvel, gripper])
            else:
                action = np.hstack([qpos, gripper])
            obs, reward, terminated, truncated, info = self.env.step(action)
            self.elapsed_steps += 1
            if self.print_env_info:
                print(
                    f"[{self.elapsed_steps:3}] Env Output: reward={reward} info={info}"
                )
            if self.vis:
                self.base_env.render_human()
        return obs, reward, terminated, truncated, info

    def move_to_pose_with_RRTConnect(
        self, pose: sapien.Pose, dry_run: bool = False, refine_steps: int = 0
    ):
        if self._timed_out():
            return -1
        pose = to_sapien_pose(pose)
        if self.grasp_pose_visual is not None:
            self.grasp_pose_visual.set_pose(pose)
        goal_xyzw = _pose_to_xyzw(pose)
        full_qpos = self._get_full_qpos()
        result = self.planner.plan_qpos_to_pose(
            goal_xyzw,
            full_qpos,
            time_step=self.base_env.control_timestep,
            use_point_cloud=self.use_point_cloud,
            wrt_world=True,
        )
        if result["status"] != "Success":
            print(result["status"])
            self.render_wait()
            return -1

        # Check if any arm joint travels more than pi; re-plan if needed.
        goal_qpos_raw = result["position"][-1]
        goal_qpos = self._unwrap_qpos(goal_qpos_raw, full_qpos)
        needs_replan = np.any(
            np.abs(goal_qpos[:NUM_ARM_JOINTS] - goal_qpos_raw[:NUM_ARM_JOINTS]) > 0.1
        )
        if needs_replan:
            result2 = self.planner.plan_qpos_to_qpos(
                [goal_qpos], full_qpos,
                time_step=self.base_env.control_timestep,
                use_point_cloud=self.use_point_cloud,
            )
            if result2["status"] == "Success":
                result = result2

        self.render_wait()
        if dry_run:
            return result
        return self.follow_path(result, refine_steps=refine_steps)

    def move_to_pose_with_screw(
        self, pose: sapien.Pose, dry_run: bool = False, refine_steps: int = 0
    ):
        if self._timed_out():
            return -1
        pose = to_sapien_pose(pose)
        if self.grasp_pose_visual is not None:
            self.grasp_pose_visual.set_pose(pose)
        goal_xyzw = _pose_to_xyzw(pose)
        full_qpos = self._get_full_qpos()

        # Try screw plan twice
        result = self.planner.plan_screw(
            goal_xyzw, full_qpos,
            time_step=self.base_env.control_timestep,
        )
        if result["status"] != "Success":
            result = self.planner.plan_screw(
                goal_xyzw, full_qpos,
                time_step=self.base_env.control_timestep,
            )
        # Fallback to RRT if screw fails
        if result["status"] != "Success":
            result = self.planner.plan_qpos_to_pose(
                goal_xyzw, full_qpos,
                time_step=self.base_env.control_timestep,
                use_point_cloud=self.use_point_cloud,
                wrt_world=True,
            )
        if result["status"] != "Success":
            print(result["status"])
            self.render_wait()
            return -1

        # Check if any arm joint travels more than pi (unnecessary full turn).
        # If so, unwrap the goal and re-plan in joint space for a shorter path.
        goal_qpos_raw = result["position"][-1]
        goal_qpos = self._unwrap_qpos(goal_qpos_raw, full_qpos)
        needs_replan = np.any(
            np.abs(goal_qpos[:NUM_ARM_JOINTS] - goal_qpos_raw[:NUM_ARM_JOINTS]) > 0.1
        )
        if needs_replan:
            result2 = self.planner.plan_qpos_to_qpos(
                [goal_qpos], full_qpos,
                time_step=self.base_env.control_timestep,
                use_point_cloud=self.use_point_cloud,
            )
            if result2["status"] == "Success":
                result = result2

        self.render_wait()
        if dry_run:
            return result
        return self.follow_path(result, refine_steps=refine_steps)

    def open_gripper(self):
        if self._timed_out():
            return -1
        self.gripper_state = OPEN
        gripper = self._gripper_action()
        qpos_arm = self.robot.get_qpos()[0, :NUM_ARM_JOINTS].cpu().numpy()
        for i in range(6):
            if self.control_mode == "pd_joint_pos":
                action = np.hstack([qpos_arm, gripper])
            else:
                action = np.hstack([qpos_arm, np.zeros(NUM_ARM_JOINTS), gripper])
            obs, reward, terminated, truncated, info = self.env.step(action)
            self.elapsed_steps += 1
            if self.print_env_info:
                print(
                    f"[{self.elapsed_steps:3}] Env Output: reward={reward} info={info}"
                )
            if self.vis:
                self.base_env.render_human()
        return obs, reward, terminated, truncated, info

    def close_gripper(self, t=6, gripper_state=CLOSED):
        if self._timed_out():
            return -1
        self.gripper_state = gripper_state
        gripper = self._gripper_action()
        qpos_arm = self.robot.get_qpos()[0, :NUM_ARM_JOINTS].cpu().numpy()
        for i in range(t):
            if self.control_mode == "pd_joint_pos":
                action = np.hstack([qpos_arm, gripper])
            else:
                action = np.hstack([qpos_arm, np.zeros(NUM_ARM_JOINTS), gripper])
            obs, reward, terminated, truncated, info = self.env.step(action)
            self.elapsed_steps += 1
            if self.print_env_info:
                print(
                    f"[{self.elapsed_steps:3}] Env Output: reward={reward} info={info}"
                )
            if self.vis:
                self.base_env.render_human()
        return obs, reward, terminated, truncated, info

    def add_box_collision(self, extents: np.ndarray, pose: sapien.Pose):
        self.use_point_cloud = True
        box = trimesh.creation.box(extents, transform=pose.to_transformation_matrix())
        pts, _ = trimesh.sample.sample_surface(box, 256)
        if self.all_collision_pts is None:
            self.all_collision_pts = pts
        else:
            self.all_collision_pts = np.vstack([self.all_collision_pts, pts])
        self.planner.update_point_cloud(self.all_collision_pts)

    def add_collision_pts(self, pts: np.ndarray):
        if self.all_collision_pts is None:
            self.all_collision_pts = pts
        else:
            self.all_collision_pts = np.vstack([self.all_collision_pts, pts])
        self.planner.update_point_cloud(self.all_collision_pts)

    def clear_collisions(self):
        self.all_collision_pts = None
        self.use_point_cloud = False

    def close(self):
        pass


from transforms3d import quaternions


def build_xarm_gripper_grasp_pose_visual(scene: NEBULAScene):
    builder = scene.create_actor_builder()
    grasp_pose_visual_width = 0.01
    grasp_width = 0.04

    builder.add_sphere_visual(
        pose=sapien.Pose(p=[0, 0, 0.0]),
        radius=grasp_pose_visual_width,
        material=sapien.render.RenderMaterial(base_color=[0.3, 0.4, 0.8, 0.7])
    )

    builder.add_box_visual(
        pose=sapien.Pose(p=[0, 0, -0.07]),
        half_size=[grasp_pose_visual_width, grasp_pose_visual_width, 0.02],
        material=sapien.render.RenderMaterial(base_color=[0, 1, 0, 0.7]),
    )
    builder.add_box_visual(
        pose=sapien.Pose(p=[0, 0, -0.04]),
        half_size=[grasp_pose_visual_width, grasp_width, grasp_pose_visual_width],
        material=sapien.render.RenderMaterial(base_color=[0, 1, 0, 0.7]),
    )
    builder.add_box_visual(
        pose=sapien.Pose(
            p=[
                0.03 - grasp_pose_visual_width * 3,
                grasp_width + grasp_pose_visual_width,
                0.03 - 0.04,
            ],
            q=quaternions.axangle2quat(np.array([0, 1, 0]), theta=np.pi / 2),
        ),
        half_size=[0.035, grasp_pose_visual_width, grasp_pose_visual_width],
        material=sapien.render.RenderMaterial(base_color=[0, 0, 1, 0.7]),
    )
    builder.add_box_visual(
        pose=sapien.Pose(
            p=[
                0.03 - grasp_pose_visual_width * 3,
                -grasp_width - grasp_pose_visual_width,
                0.03 - 0.04,
            ],
            q=quaternions.axangle2quat(np.array([0, 1, 0]), theta=np.pi / 2),
        ),
        half_size=[0.035, grasp_pose_visual_width, grasp_pose_visual_width],
        material=sapien.render.RenderMaterial(base_color=[1, 0, 0, 0.7]),
    )
    grasp_pose_visual = builder.build_kinematic(name="grasp_pose_visual")
    return grasp_pose_visual
