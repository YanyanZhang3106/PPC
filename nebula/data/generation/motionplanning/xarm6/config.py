"""
Motion Planning Solutions Configuration for XArm6 GripperG2
This file contains the mapping of task names to their corresponding solution functions.
"""

from nebula.data.generation.motionplanning.xarm6.solutions import *

SOLUTIONS_CONFIG = {
   # ===== CONTROL SOLUTIONS =====
   "Control-PlaceSphere-Easy": ControlEasyPlaceSphereSolution,
   "Control-PushCube-Easy": ControlPushCubeEasySolution,
   "Control-StackCube-Easy": ControlStackCubeEasySolution,
   "Control-PlaceSphere-Medium": ControlPlaceSphereMediumSolution,
   "Control-PushCube-Medium": ControlPushCubeMediumSolution,
   "Control-StackCube-Medium": ControlStackCubeMediumSolution,
   "Control-PlaceSphere-Hard": ControlPlaceSphereHardSolution,
   "Control-PushCube-Hard": ControlPushCubeHardSolution,
   "Control-StackCube-Hard": ControlStackCubeHardSolution,

   # ===== PERCEPTION SOLUTIONS =====
   "Perception-Color-Easy": PerceptionColorEasySolution,
   "Perception-Color-Medium": PerceptionColorMediumSolution,
   "Perception-Color-Hard": PerceptionColorHardSolution,
   "Perception-Shape-Easy": PerceptionShapeEasySolution,
   "Perception-Shape-Medium": PerceptionShapeMediumSolution,
   "Perception-Shape-Hard": PerceptionShapeHardSolution,
   "Perception-Size-Easy": PerceptionSizeEasySolution,
   "Perception-Size-Medium": PerceptionSizeMediumSolution,
   "Perception-Size-Hard": PerceptionSizeHardSolution,

   # ===== SPATIAL SOLUTIONS =====
   "Spatial-PlaceSphere-Easy": SpatialPlaceSphereEasySolution,
   "Spatial-PushCube-Easy": SpatialPushCubeEasySolution,
   "Spatial-PlaceSphere-Medium": SpatialPlaceSphereMediumSolution,
   "Spatial-PushCube-Medium": SpatialPushCubeMediumSolution,
   "Spatial-PlaceSphere-Hard": SpatialPlaceSphereHardSolution,
   "Spatial-PushCube-Hard": SpatialPushCubeHardSolution,

   # ===== LANGUAGE SOLUTIONS =====
   "Language-LogicOps-Easy": LanguageLogicOpsEasySolution,
   "Language-LogicOps-Medium": LanguageLogicOpsMediumSolution,
   "Language-LogicOps-Hard": LanguageLogicOpsHardSolution,
   "Language-Ambiguity-Easy": LanguageAmbiguityEasySolution,
   "Language-Ambiguity-Medium": LanguageAmbiguityMediumSolution,
   "Language-Ambiguity-Hard": LanguageAmbiguityHardSolution,
   "Language-Error-Easy": LanguageErrorEasySolution,
   "Language-Error-Medium": LanguageErrorMediumSolution,
   "Language-Error-Hard": LanguageErrorHardSolution,

   # ===== DYNAMIC SOLUTIONS =====
   "Dynamic-PushCube-Easy": DynamicPushCubeEasySolution,
   "Dynamic-PushCube-Medium": DynamicPushCubeMediumSolution,
   "Dynamic-PushCube-Hard": DynamicPushCubeHardSolution,
   "Dynamic-PlaceSphere-Easy": DynamicPlaceSphereEasySolution,
   "Dynamic-PlaceSphere-Medium": DynamicPlaceSphereMediumSolution,
   "Dynamic-PlaceSphere-Hard": DynamicPlaceSphereHardSolution,
   "Dynamic-PressButton-Easy": DynamicPressButtonEasySolution,
   "Dynamic-PressButton-Medium": DynamicPressButtonMediumSolution,
   "Dynamic-PressButton-Hard": DynamicPressButtonHardSolution,

   # ===== MOVEBENCH SOLUTIONS =====
   "MoveBench-PickStaticCube-v0": MoveBenchPickStaticCubeSolution,
   "MoveBench-PickMovingCube-v0": MoveBenchPickMovingCubeSolution,
   "MoveBench-PickMovingCubeEasy-v0": MoveBenchPickMovingCubeEasySolution,
   "MoveBench-PickMovingCubeMedium-v0": MoveBenchPickMovingCubeMediumSolution,
   "MoveBench-PickMovingCubeHard-v0": MoveBenchPickMovingCubeHardSolution,
   "MoveBench-PickAcceleratingCube-v0": MoveBenchPickAcceleratingCubeSolution,
   "MoveBench-PickRandomWalkCube-v0": MoveBenchPickRandomWalkCubeSolution,
   "MoveBench-PickStopAndGoCube-v0": MoveBenchPickStopAndGoCubeSolution,
   "MoveBench-PickTeleportingCube-v0": MoveBenchPickTeleportingCubeSolution,
   # YCB object variants: reuse the static cube solution (top-down grasp).
   # cube_half_size is wired to each object's half_height in the env, so the
   # solution's APPROACH_HEIGHT / GRASP_HEIGHT references remain correct.
   # PickStaticYCB-{obj} variants are registered programmatically below,
   # one per object in CANDIDATE_YCB.
}


# ===== MoveBench static-YCB variants (generated) =====
# The YCB envs expose the same `base_env.cube` actor attribute as their cube
# counterpart, so the same solver function works.
from nebula.benchmarks.movebench.pick_static_ycb import CANDIDATE_YCB as _CANDIDATE_YCB

for _oid in _CANDIDATE_YCB:
    SOLUTIONS_CONFIG[f"MoveBench-PickStaticYCB-{_oid}-v0"] = MoveBenchPickStaticCubeSolution


# ===== MoveBench Random-YCB env ids (single env per regime, obj resampled per episode) =====
SOLUTIONS_CONFIG.update({
    "MoveBench-PickStaticYCBRandom-v0":       MoveBenchPickStaticYCBRandomSolution,
    "MoveBench-PickMovingYCBEasyRandom-v0":   MoveBenchPickMovingYCBEasyRandomSolution,
    "MoveBench-PickMovingYCBMediumRandom-v0": MoveBenchPickMovingYCBMediumRandomSolution,
    "MoveBench-PickMovingYCBHardRandom-v0":   MoveBenchPickMovingYCBHardRandomSolution,
    "MoveBench-PickAcceleratingYCBEasyRandom-v0": MoveBenchPickAcceleratingYCBEasyRandomSolution,
    "MoveBench-PickAcceleratingYCBRandom-v0": MoveBenchPickAcceleratingYCBRandomSolution,
    "MoveBench-PickAcceleratingYCBHardRandom-v0": MoveBenchPickAcceleratingYCBHardRandomSolution,
    "MoveBench-PickRandomWalkYCBRandom-v0":   MoveBenchPickRandomWalkYCBRandomSolution,
    "MoveBench-PickStopAndGoYCBRandom-v0":    MoveBenchPickStopAndGoYCBRandomSolution,
    "MoveBench-PickTeleportingYCBRandom-v0":  MoveBenchPickTeleportingYCBRandomSolution,
})
