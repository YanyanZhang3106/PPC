"""
Motion Planning Solutions Configuration
This file contains the mapping of task names to their corresponding solution functions.
"""

from nebula.data.generation.motionplanning.panda.solutions import *

SOLUTIONS_CONFIG = {
   # ===== PRIMARY SOLUTIONS =====
   "Primary-PlaceSphere": PrimaryPlaceSphereSolution,
   "Primary-PickCube": PrimaryPickCubeSolution,
   "Primary-StackCube": PrimaryStackCubeSolution,
   "Primary-PressSwitch": PrimaryPressSwitchSolution,
   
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

}

