import core
import camera as cm
import keyframe_matcher
import trajectory_generators
import scene

import cv2
import numpy as np
import json
from pathlib import Path
import dataclasses
from typing import Any

class NumpyEncoder(json.JSONEncoder):
    def default(self, o: Any) -> Any:
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return super().default(o)

def get_homography(src_pts: np.ndarray, dst_pts: np.ndarray):
    """
    src_pts: 4x2 (x, y)
    dst_pts: 4x2 (u, v)
    """

    A = np.zeros((8, 9), dtype=np.float64)

    for i in range(4):
        x, y = src_pts[i]
        u, v = dst_pts[i]

        A[2 * i] = [-x, -y, -1, 0, 0, 0, x * u, y * u, u]
        A[2 * i + 1] = [0, 0, 0, -x, -y, -1, x * v, y * v, v]

    _, _, Vh = np.linalg.svd(A)  # solves A@h = 0, with Vh[-1] as solution
    h = Vh[-1]

    H = h.reshape(3, 3)
    H = H / H[2, 2]

    return H
    
class Simulator:
    def __init__(self, camera: cm.Camera, 
                 world: core.World, 
                 trajectory: list[core.CameraPose], 
                 key_frame_matcher: keyframe_matcher.KeyframeMatcher):
        self.camera = camera
        self.world = world
        self.trajectory = trajectory
        self.key_frame_matcher = key_frame_matcher
        self.closeness_z_threshold = 0.5
        self.minimum_visible_width = 35.0

    def _get_sorted_visible_features(self, camera_pose: core.CameraPose, word: core.World) -> list[core.SceneFeature]:
        """
        Features are provided from the farthest to closest. So that can be easily drawed.
        """
        def filter_framed_projections(hom_2d: np.ndarray, object_width: float) -> np.ndarray:
            z = hom_2d[:, 2]
            valid_z = z > self.closeness_z_threshold # too close to camera center is negletible.
            
            s = np.zeros_like(z)
            s[valid_z] = self.camera.fx * object_width / z[valid_z] # assumes features to be a plane square
            valid_s = s >= self.minimum_visible_width # width/height pixel size. valid only projected objects grater than this value (object starts to be seen in horizon)
            
            combined_mask = valid_z & valid_s
            valid_indices = np.where(combined_mask)[0]
            
            u = hom_2d[valid_indices, 0] / z[valid_indices]
            v = hom_2d[valid_indices, 1] / z[valid_indices]
            s_valid = s[valid_indices]
            
            u_int = u.astype(np.int32)
            v_int = v.astype(np.int32)
            s_int = s_valid.astype(np.int32)
            half_size = s_int // 2
            
            valid_uv = (
                (u_int - half_size >= 0)
                & (u_int + half_size + 1 < self.camera.width)
                & (v_int - half_size >= 0)
                & (v_int + half_size + 1 < self.camera.height)
            )
            
            return valid_indices[valid_uv]

        def sort_projections(hom_pts: np.ndarray):
            z = hom_pts[:, 2]
            sorted_indices = np.argsort(z)[::-1]
            return sorted_indices

        world_pts_3d = np.array([f.pt3d for f in word.features], dtype=np.float64)
        world_hom_2d = self.camera.project(world_pts_3d, camera_pose)
        framed_idxs = filter_framed_projections(world_hom_2d, self.world.object_width)
        sorted_idxs = sort_projections(world_hom_2d[framed_idxs])
        good_projections_idxs = framed_idxs[sorted_idxs]

        sorted_features = [self.world.features[i] for i in good_projections_idxs]
        return sorted_features

    @dataclasses.dataclass
    class FeatureCorner:
        feature_id: int
        corners_2d: np.ndarray

    def _project_features_corners(self, features: list[core.SceneFeature], camera_pose: core.CameraPose) -> list[FeatureCorner]:
        hw = self.world.object_width / 2.0
        features_corners = []
        for feature in features:
            pt3d = feature.pt3d
            # features are defined here as being planar with the xy plane
            corners_3d = np.array([
                [pt3d[0] - hw, pt3d[1] - hw, pt3d[2]],
                [pt3d[0] + hw, pt3d[1] - hw, pt3d[2]],
                [pt3d[0] + hw, pt3d[1] + hw, pt3d[2]],
                [pt3d[0] - hw, pt3d[1] + hw, pt3d[2]]
            ], dtype=np.float64)
            corners_hom = self.camera.project(corners_3d, camera_pose)
            if np.any(corners_hom[:, 2] <= self.closeness_z_threshold):
                continue
            corners_2d = corners_hom[:, :2] / corners_hom[:, 2:3]
            features_corners.append(self.FeatureCorner(feature.feature_id, corners_2d))

        return features_corners

    def _compute_feature_homography(self, original_feature_size: tuple[int,int], projected_corners: np.ndarray) -> np.ndarray:
        get_src_corners = lambda h,w: np.array([ [0, 0], [w, 0], [w, h], [0, h] ], dtype=np.float32)
        h,w = original_feature_size
        src_corners = get_src_corners(h,w)
        x_min = int(np.floor(np.min(projected_corners[:, 0])))
        y_min = int(np.floor(np.min(projected_corners[:, 1])))
        local_dst_corners = projected_corners - np.array([x_min, y_min], dtype=np.float32)
        H = get_homography(src_corners, local_dst_corners)
        return H

    @dataclasses.dataclass
    class FeatureProjection:
        homography: np.ndarray
        feature: core.SceneFeature
        projected_corners: np.ndarray

    def _get_frame_feature_mask(self, features_projections: list[FeatureProjection]) -> tuple[np.ndarray, np.ndarray]:
        frame_mask = np.full((self.camera.height, self.camera.width), -1, dtype=np.int32)
        frame = np.zeros(frame_mask.shape, dtype=np.uint8)

        for f in features_projections:
            feature = f.feature
            x_min = int(np.floor(np.min(f.projected_corners[:, 0])))
            y_min = int(np.floor(np.min(f.projected_corners[:, 1])))
            x_max = int(np.floor(np.max(f.projected_corners[:, 0])))
            y_max = int(np.floor(np.max(f.projected_corners[:, 1])))
            
            projected_w = x_max - x_min
            projected_h = y_max - y_min
            warped_pattern = cv2.warpPerspective(feature.pattern, f.homography, (projected_w, projected_h))
            
            roi_pattern = np.where(warped_pattern > 0)

            # reframe the indices into frame img coordinates
            y_indices = roi_pattern[0] + y_min
            x_indices = roi_pattern[1] + x_min
            
            valid_indices = (y_indices >= 0) & (y_indices < self.camera.height) & (x_indices >= 0) & (x_indices < self.camera.width)
            
            frame_mask[y_indices[valid_indices], x_indices[valid_indices]] = feature.feature_id
            frame[y_indices[valid_indices], x_indices[valid_indices]] = warped_pattern[roi_pattern[0][valid_indices], roi_pattern[1][valid_indices]]
            
        return frame, frame_mask

    def _generate_observations(self, frame_mask: np.ndarray, feature_corners: list[FeatureCorner]) -> list[core.FrameObservation]:
        observations = []
        mask_h, mask_w = frame_mask.shape
        
        visible_ids = set(np.unique(frame_mask))
        
        for feature_corner in feature_corners:
            id = feature_corner.feature_id

            if id in visible_ids:
                x = int(np.floor(np.mean(feature_corner.corners_2d[:, 0])))
                y = int(np.floor(np.mean(feature_corner.corners_2d[:, 1])))
                
                if 0 <= x < mask_w and 0 <= y < mask_h:
                    observations.append(core.FrameObservation(id, x, y))

        return observations

    def run(self, output_dir: Path, fps: int) -> None:
        video_path = output_dir / "trajectory_simulation.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(
            str(video_path),
            fourcc,
            float(fps),
            (self.camera.width, self.camera.height),
            isColor=False
        )

        frames_observations = []
        total_frames = len(self.trajectory)
        for idx, camera_pose in enumerate(self.trajectory):
            features = self._get_sorted_visible_features(camera_pose, self.world)
            projected_corners = self._project_features_corners(features, camera_pose)
            homographies = [self._compute_feature_homography(features[i].pattern.shape, 
                                                            projected_corners[i].corners_2d) 
                                                for i in range(len(features))]
            feature_projections = [Simulator.FeatureProjection(h, f, c.corners_2d) 
                                for h,f,c in zip(homographies, features, projected_corners)]
            frame, frame_mask = self._get_frame_feature_mask(feature_projections)
            frame_obs = self._generate_observations(frame_mask, projected_corners)
            frames_observations.append(core.FrameObservations(idx, frame_obs))
            out.write(frame)
            percentage = (idx + 1) / total_frames * 100
            print(f"\r{percentage:.2f}%", end="", flush=True)
        print()
        out.release()

        output_dir.mkdir(parents=True, exist_ok=True)
        with open(output_dir / "camera_intrinsics.json", "w") as f:
            json.dump(self.camera.get_intrinsics_dict(), f, indent=1)
            
        with open(output_dir / "f_obs_matches_nominal.json", "w") as f:
            frames_observation_nominal = self.key_frame_matcher.find_matches(frames_observations)
            matches_dict = [dataclasses.asdict(match) for match in frames_observation_nominal]
            json.dump(matches_dict, f, cls=NumpyEncoder, separators=(',', ':'), indent=1)

        with open(output_dir / "f_obs" / "frames_observations.json", "w") as f:
            observations_dict = [dataclasses.asdict(obs) for obs in frames_observations]
            json.dump(observations_dict, f, cls=NumpyEncoder, indent=1)


def main() -> None:
    camera = cm.Camera(fx=2400.0, fy=2400.0, cx=960.0, cy=540.0, width=1920, height=1080)
    world = scene.Scene(num_features=30000, object_width=0.5, world_boundary=50).get_world()
    fps = 30
    traj = trajectory_generators.RotateSquareTrajectory(fps, velocity=4.0, 
                                                        turn_duration=2.0, 
                                                        forward_duration=4.0, 
                                                        rx_degree=20, 
                                                        ry_degree=15, 
                                                        rz_degree=0).generate()
    keyframe_obs = keyframe_matcher.KeyframeMatcher(step=5)
    simulator = Simulator(camera, world, traj, keyframe_obs)
    
    out_dir = Path(__file__).resolve().parent / "out"
    simulator.run(out_dir, fps)

if __name__ == "__main__":
    main()