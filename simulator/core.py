from dataclasses import dataclass

import numpy as np

@dataclass
class FrameObservation:
    feature_id: int
    x: int
    y: int
@dataclass
class FrameObservations:
    frame_idx: int
    observations: list[FrameObservation]

@dataclass
class FrameObservationMatch:
    frame1_id: int
    frame2_id: int
    pts2d_1: list[tuple[int, int]]
    pts2d_2: list[tuple[int, int]]

@dataclass
class CameraPose:
    R_world: np.ndarray
    t_world: np.ndarray

@dataclass
class SceneFeature:
    feature_id: int
    pattern: np.ndarray
    corners_3d: np.ndarray

@dataclass
class World:
    features: list[SceneFeature]
    world_boundary: float
    object_width: float
