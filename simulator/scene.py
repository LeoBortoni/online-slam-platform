import cv2
import numpy as np
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List

@dataclass
class SceneFeature:
    feature_id: int
    pt3d: np.ndarray
    pattern: np.ndarray

@dataclass
class World:
    features: List[SceneFeature]
    world_boundary: float
    object_width: float

class Scene:
    def __init__(self, num_features: int, object_width: float, world_boundary: int, patch_size = (64,64)) -> None:
        np.random.seed(42)
        # The universe has x,y,z varying from [-world_boundary, +world_boundary]
        features_coordinates = np.random.uniform(
            low=-world_boundary,
            high=+world_boundary,
            size=(num_features, 3)
        )
        patterns = np.zeros((num_features, patch_size[0], patch_size[1]), dtype=np.uint8)
        _color = (150,255)
        _thickness = (1, 4)
        
        for i in range(num_features):
            patch = np.zeros(patch_size, dtype=np.uint8) # patch all dark
            for _ in range(np.random.randint(4, 10)):
                pt1 = (np.random.randint(0, patch_size[0]), np.random.randint(0, patch_size[1]))
                pt2 = (np.random.randint(0, patch_size[0]), np.random.randint(0, patch_size[1]))
                color = int(np.random.randint(_color[0], _color[1]))
                thickness = np.random.randint(_thickness[0], _thickness[1])
                cv2.line(patch, pt1, pt2, color, thickness)
            patterns[i] = cv2.GaussianBlur(patch, (3, 3), 0.5)
            
        self._features = []
        for i in range(num_features):
            self._features.append(SceneFeature(feature_id=i, pt3d=features_coordinates[i], pattern=patterns[i]))
        self._world = World(self._features, float(world_boundary), object_width)

    def get_world(self) -> World:
        return self._world