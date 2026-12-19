from copy import deepcopy

import numpy as np
import sapien
import torch

from nebula import PACKAGE_ASSET_DIR
from nebula.core.embodiment.manipulator import BaseAgent, Keyframe
from nebula.core.embodiment.actuators import *
from nebula.core.embodiment.registration import register_agent
from nebula.utils import common, sapien_utils
from nebula.utils.structs.actor import Actor


@register_agent()
class XArm6WithGripper(BaseAgent):
    uid = "xarm6_with_gripper"
    urdf_path = f"{PACKAGE_ASSET_DIR}/robots/xarm6/xarm6_with_gripper.urdf"
    urdf_config = dict(
        _materials=dict(
            gripper=dict(static_friction=2.0, dynamic_friction=2.0, restitution=0.0)
        ),
        link=dict(
            left_finger=dict(
                material="gripper", patch_radius=0.1, min_patch_radius=0.1
            ),
            right_finger=dict(
                material="gripper", patch_radius=0.1, min_patch_radius=0.1
            ),
        ),
    )

    keyframes = dict(
        rest=Keyframe(
            qpos=np.array(
                [
                    0.0,      # joint1
                    0.22,     # joint2
                    -1.23,    # joint3
                    0.0,      # joint4
                    1.01,     # joint5
                    0.0,      # joint6
                    # Gripper (6 joints, open)
                    0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                ]
            ),
            pose=sapien.Pose(),
        )
    )

    arm_joint_names = [
        "joint1",
        "joint2",
        "joint3",
        "joint4",
        "joint5",
        "joint6",
    ]
    
    # xarm6/xarm6_with_gripper.urdf has 6 active gripper joints (no drive_joint/mimic)
    gripper_joint_names = [
        "left_outer_knuckle_joint",
        "left_inner_knuckle_joint",
        "right_outer_knuckle_joint",
        "right_inner_knuckle_joint",
        "left_finger_joint",
        "right_finger_joint",
    ]
    
    passive_gripper_joint_names = []
    
    # xarm6 URDF uses "eef" as end-effector link name
    ee_link_name = "eef"

    arm_stiffness = 1e4
    arm_damping = 1e3
    arm_force_limit = 100

    gripper_stiffness = 1e5
    gripper_damping = 2000
    gripper_force_limit = 50  # Based on URDF effort limit

    @property
    def _controller_configs(self):
        # -------------------------------------------------------------------------- #
        # Arm
        # -------------------------------------------------------------------------- #
        arm_pd_joint_pos = PDJointPosControllerConfig(
            self.arm_joint_names,
            lower=None,
            upper=None,
            stiffness=self.arm_stiffness,
            damping=self.arm_damping,
            force_limit=self.arm_force_limit,
            normalize_action=False,
        )
        arm_pd_joint_delta_pos = PDJointPosControllerConfig(
            self.arm_joint_names,
            lower=-0.1,
            upper=0.1,
            stiffness=self.arm_stiffness,
            damping=self.arm_damping,
            force_limit=self.arm_force_limit,
            use_delta=True,
        )
        arm_pd_joint_target_delta_pos = deepcopy(arm_pd_joint_delta_pos)
        arm_pd_joint_target_delta_pos.use_target = True

        # PD ee position
        arm_pd_ee_delta_pos = PDEEPosControllerConfig(
            joint_names=self.arm_joint_names,
            pos_lower=-0.1,
            pos_upper=0.1,
            stiffness=self.arm_stiffness,
            damping=self.arm_damping,
            force_limit=self.arm_force_limit,
            ee_link=self.ee_link_name,
            urdf_path=self.urdf_path,
        )
        arm_pd_ee_delta_pose = PDEEPoseControllerConfig(
            joint_names=self.arm_joint_names,
            pos_lower=-0.1,
            pos_upper=0.1,
            rot_lower=-0.1,
            rot_upper=0.1,
            stiffness=self.arm_stiffness,
            damping=self.arm_damping,
            force_limit=self.arm_force_limit,
            ee_link=self.ee_link_name,
            urdf_path=self.urdf_path,
        )
        arm_pd_ee_pose = PDEEPoseControllerConfig(
            joint_names=self.arm_joint_names,
            pos_lower=None,
            pos_upper=None,
            stiffness=self.arm_stiffness,
            damping=self.arm_damping,
            force_limit=self.arm_force_limit,
            ee_link=self.ee_link_name,
            urdf_path=self.urdf_path,
            use_delta=False,
            normalize_action=False,
        )

        arm_pd_ee_target_delta_pos = deepcopy(arm_pd_ee_delta_pos)
        arm_pd_ee_target_delta_pos.use_target = True
        arm_pd_ee_target_delta_pose = deepcopy(arm_pd_ee_delta_pose)
        arm_pd_ee_target_delta_pose.use_target = True

        # PD joint velocity
        arm_pd_joint_vel = PDJointVelControllerConfig(
            self.arm_joint_names,
            -1.0,
            1.0,
            self.arm_damping,
            self.arm_force_limit,
        )

        # PD joint position and velocity
        arm_pd_joint_pos_vel = PDJointPosVelControllerConfig(
            self.arm_joint_names,
            None,
            None,
            self.arm_stiffness,
            self.arm_damping,
            self.arm_force_limit,
            normalize_action=False,
        )
        arm_pd_joint_delta_pos_vel = PDJointPosVelControllerConfig(
            self.arm_joint_names,
            -0.1,
            0.1,
            self.arm_stiffness,
            self.arm_damping,
            self.arm_force_limit,
            use_delta=True,
        )

        # -------------------------------------------------------------------------- #
        # Gripper
        # -------------------------------------------------------------------------- #
        # Passive controller only when we have mimic joints (empty for xarm6 URDF)
        passive_gripper_joints = (
            PassiveActuatorConfig(
                joint_names=self.passive_gripper_joint_names,
                damping=0,
                friction=0,
            )
            if self.passive_gripper_joint_names
            else None
        )

        # Main gripper controller
        # Limits: 0 (open) to 0.85 (closed) based on URDF
        gripper_pd_joint_pos = PDJointPosControllerConfig(
            self.gripper_joint_names,
            lower=0.0,
            upper=0.85,
            stiffness=self.gripper_stiffness,
            damping=self.gripper_damping,
            force_limit=self.gripper_force_limit,
            normalize_action=False,
        )

        gripper_pd_joint_delta_pos = PDJointPosControllerConfig(
            self.gripper_joint_names,
            lower=-0.15,
            upper=0.15,
            stiffness=self.gripper_stiffness,
            damping=self.gripper_damping,
            force_limit=self.gripper_force_limit,
            use_delta=True,
            normalize_action=True,
        )

        def _mode_config(arm_cfg, gripper_cfg):
            out = dict(arm=arm_cfg, gripper=gripper_cfg)
            if passive_gripper_joints is not None:
                out["gripper_passive"] = passive_gripper_joints
            return out

        controller_configs = dict(
            pd_joint_delta_pos=_mode_config(arm_pd_joint_delta_pos, gripper_pd_joint_delta_pos),
            pd_joint_pos=_mode_config(arm_pd_joint_pos, gripper_pd_joint_pos),
            pd_ee_delta_pos=_mode_config(arm_pd_ee_delta_pos, gripper_pd_joint_delta_pos),
            pd_ee_delta_pose=_mode_config(arm_pd_ee_delta_pose, gripper_pd_joint_delta_pos),
            pd_ee_pose=_mode_config(arm_pd_ee_pose, gripper_pd_joint_pos),
            pd_joint_target_delta_pos=_mode_config(arm_pd_joint_target_delta_pos, gripper_pd_joint_delta_pos),
            pd_ee_target_delta_pos=_mode_config(arm_pd_ee_target_delta_pos, gripper_pd_joint_delta_pos),
            pd_ee_target_delta_pose=_mode_config(arm_pd_ee_target_delta_pose, gripper_pd_joint_delta_pos),
            pd_joint_vel=_mode_config(arm_pd_joint_vel, gripper_pd_joint_pos),
            pd_joint_pos_vel=_mode_config(arm_pd_joint_pos_vel, gripper_pd_joint_pos),
            pd_joint_delta_pos_vel=_mode_config(arm_pd_joint_delta_pos_vel, gripper_pd_joint_delta_pos),
        )

        # Make a deepcopy in case users modify any config
        return deepcopy_dict(controller_configs)

    def _after_loading_articulation(self):
        # Disable collisions between gripper links and arm links
        # Based on SRDF collision pairs
        gripper_links = [
            "xarm_gripper_base_link",
            "left_outer_knuckle",
            "left_finger",
            "left_inner_knuckle",
            "right_outer_knuckle",
            "right_finger",
            "right_inner_knuckle",
            "link6",  # Adjacent to gripper
        ]
        for link_name in gripper_links:
            if link_name in self.robot.links_map:
                link = self.robot.links_map[link_name]
                link.set_collision_group_bit(group=2, bit_idx=31, bit=1)

    def _after_init(self):
        # Get finger links for grasping detection
        self.finger1_link = sapien_utils.get_obj_by_name(
            self.robot.get_links(), "left_finger"
        )
        self.finger2_link = sapien_utils.get_obj_by_name(
            self.robot.get_links(), "right_finger"
        )
        # Get TCP link - use links_map for more reliable access
        if self.ee_link_name in self.robot.links_map:
            self.tcp = self.robot.links_map[self.ee_link_name]
        else:
            # Fallback to gripper base link if link_tcp doesn't exist
            self.tcp = self.robot.links_map.get("xarm_gripper_base_link")
            if self.tcp is None:
                raise ValueError(f"Could not find TCP link: {self.ee_link_name} or xarm_gripper_base_link")

    def is_grasping(self, object: Actor, min_force=0.5, max_angle=85):
        """Check if the robot is grasping an object

        Args:
            object (Actor): The object to check if the robot is grasping
            min_force (float, optional): Minimum force before the robot is considered to be grasping the object in Newtons. Defaults to 0.5.
            max_angle (int, optional): Maximum angle of contact to consider grasping. Defaults to 85.
        """
        l_contact_forces = self.scene.get_pairwise_contact_forces(
            self.finger1_link, object
        )
        r_contact_forces = self.scene.get_pairwise_contact_forces(
            self.finger2_link, object
        )
        lforce = torch.linalg.norm(l_contact_forces, axis=1)
        rforce = torch.linalg.norm(r_contact_forces, axis=1)

        # Direction to open the gripper (fingers move outward)
        ldirection = self.finger1_link.pose.to_transformation_matrix()[..., :3, 1]
        rdirection = -self.finger2_link.pose.to_transformation_matrix()[..., :3, 1]
        langle = common.compute_angle_between(ldirection, l_contact_forces)
        rangle = common.compute_angle_between(rdirection, r_contact_forces)
        lflag = torch.logical_and(
            lforce >= min_force, torch.rad2deg(langle) <= max_angle
        )
        rflag = torch.logical_and(
            rforce >= min_force, torch.rad2deg(rangle) <= max_angle
        )
        return torch.logical_and(lflag, rflag)

    def is_static(self, threshold: float = 0.2):
        # Exclude gripper joints (drive_joint + 5 passive joints = 6 total)
        qvel = self.robot.get_qvel()[..., :-6]
        return torch.max(torch.abs(qvel), 1)[0] <= threshold

    @property
    def tcp_pos(self):
        return self.tcp.pose.p

    @property
    def tcp_pose(self):
        return self.tcp.pose

    @staticmethod
    def build_grasp_pose(approaching, closing, center):
        """Build a grasp pose (link_tcp)."""
        assert np.abs(1 - np.linalg.norm(approaching)) < 1e-3
        assert np.abs(1 - np.linalg.norm(closing)) < 1e-3
        assert np.abs(approaching @ closing) <= 1e-3
        ortho = np.cross(closing, approaching)
        T = np.eye(4)
        T[:3, :3] = np.stack([ortho, closing, approaching], axis=1)
        T[:3, 3] = center
        return sapien.Pose(T)

