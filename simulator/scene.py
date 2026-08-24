import core

import cv2
import numpy as np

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
        for i in range(num_features):
            patterns[i] = self._build_pattern(patch_size)

        corners = self._build_corners(features_coordinates, object_width)

        self._features = []
        for i in range(num_features):
            self._features.append(core.SceneFeature(feature_id=i, pattern=patterns[i], corners_3d=corners[i]))
        self._world = core.World(self._features, float(world_boundary), object_width)

    def _build_pattern(self, patch_size: tuple[int, int]) -> np.ndarray:
        _color = (150, 255)
        _thickness = (2, 5)
        _noise_std = 40.0

        patch = np.zeros(patch_size, dtype=np.uint8) # patch all dark
        for _ in range(np.random.randint(4, 10)):
            pt1 = (np.random.randint(0, patch_size[0]), np.random.randint(0, patch_size[1]))
            pt2 = (np.random.randint(0, patch_size[0]), np.random.randint(0, patch_size[1]))
            color = int(np.random.randint(_color[0], _color[1]))
            thickness = np.random.randint(_thickness[0], _thickness[1])
            cv2.line(patch, pt1, pt2, color, thickness)

        noise = np.random.normal(0.0, _noise_std, patch_size)
        # noise only where something was drawn; the floor of 1 keeps a darkened pixel inside the feature mask
        textured = np.where(patch > 0, np.clip(patch + noise, 1.0, 255.0), 0.0)

        return cv2.GaussianBlur(textured.astype(np.uint8), (3, 3), 0.5)

    def _build_corners(self, centers: np.ndarray, object_width: float) -> np.ndarray:
        num_features = centers.shape[0]

        # planes random orientation
        orientation = np.random.normal(size=(num_features, 3))
        orientation /= np.linalg.norm(orientation, axis=1, keepdims=True)

        helper = np.tile(np.array([0.0, 0.0, 1.0]), (num_features, 1))
        helper[np.abs(orientation[:, 2]) > 0.9] = np.array([1.0, 0.0, 0.0])
        u = np.cross(helper, orientation)
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        v = np.cross(orientation, u)

        hw = object_width / 2.0
        return np.stack([centers - hw * u - hw * v,
                         centers + hw * u - hw * v,
                         centers + hw * u + hw * v,
                         centers - hw * u + hw * v], axis=1)

    def get_world(self) -> core.World:
        return self._world