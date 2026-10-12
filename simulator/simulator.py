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
        self.minimum_visible_width = 20.0
        self._world_corners_3d = np.array([f.corners_3d for f in world.features], dtype=np.float64).reshape(-1, 3)

    @dataclasses.dataclass
    class VisibleFeature:
        feature: core.SceneFeature
        corners_2d: np.ndarray

    def _get_sorted_visible_features(self, camera_pose: core.CameraPose) -> list[VisibleFeature]:
        """
        Features are provided from the farthest to closest. So that can be easily drawed.
        """
        corners_hom = self.camera.project(self._world_corners_3d, camera_pose).reshape(-1, 4, 3)
        depths = corners_hom[:, :, 2]
        in_front = np.all(depths > self.closeness_z_threshold, axis=1)
        in_front_idxs = np.where(in_front)[0]

        corners_2d = corners_hom[in_front_idxs, :, :2] / depths[in_front_idxs][:, :, None]
        u = corners_2d[:, :, 0]
        v = corners_2d[:, :, 1]

        framed = (np.all(u >= 0, axis=1) & np.all(u + 1 < self.camera.width, axis=1)
                  & np.all(v >= 0, axis=1) & np.all(v + 1 < self.camera.height, axis=1))

        thickness = np.zeros(len(corners_2d))
        for i in np.where(framed)[0]:
            centered = corners_2d[i] - corners_2d[i].mean(axis=0)
            H = centered.T @ centered
            # smaller eigenvalue is the pattern thickness
            thickness[i] = np.sqrt(np.linalg.eigvalsh(H)[0])
        kept = np.where(thickness >= self.minimum_visible_width)[0]

        farthest_first = kept[np.argsort(depths[in_front_idxs][kept].mean(axis=1))[::-1]]
        return [self.VisibleFeature(self.world.features[in_front_idxs[i]], corners_2d[i]) for i in farthest_first]

    def _compute_feature_homography(self, original_feature_size: tuple[int,int], projected_corners: np.ndarray) -> np.ndarray:
        get_src_corners = lambda h,w: np.array([ [0, 0], [w, 0], [w, h], [0, h] ], dtype=np.float32)
        h,w = original_feature_size
        src_corners = get_src_corners(h,w)
        x_min = int(np.floor(np.min(projected_corners[:, 0])))
        y_min = int(np.floor(np.min(projected_corners[:, 1])))
        local_dst_corners = projected_corners - np.array([x_min, y_min], dtype=np.float32)
        H = get_homography(src_corners, local_dst_corners)
        return H

    def _get_frame_feature_mask(self, visible_features: list[VisibleFeature]) -> tuple[np.ndarray, np.ndarray]:
        frame_mask = np.full((self.camera.height, self.camera.width), -1, dtype=np.int32)
        frame = np.zeros(frame_mask.shape, dtype=np.uint8)

        for f in visible_features:
            feature = f.feature
            x_min = int(np.floor(np.min(f.corners_2d[:, 0])))
            y_min = int(np.floor(np.min(f.corners_2d[:, 1])))
            x_max = int(np.floor(np.max(f.corners_2d[:, 0])))
            y_max = int(np.floor(np.max(f.corners_2d[:, 1])))

            projected_w = x_max - x_min
            projected_h = y_max - y_min
            homography = self._compute_feature_homography(feature.pattern.shape, f.corners_2d)
            warped_pattern = cv2.warpPerspective(feature.pattern, homography, (projected_w, projected_h))
            
            roi_pattern = np.where(warped_pattern > 0)

            # reframe the indices into frame img coordinates
            y_indices = roi_pattern[0] + y_min
            x_indices = roi_pattern[1] + x_min
            
            valid_indices = (y_indices >= 0) & (y_indices < self.camera.height) & (x_indices >= 0) & (x_indices < self.camera.width)
            
            frame_mask[y_indices[valid_indices], x_indices[valid_indices]] = feature.feature_id
            frame[y_indices[valid_indices], x_indices[valid_indices]] = warped_pattern[roi_pattern[0][valid_indices], roi_pattern[1][valid_indices]]
            
        return frame, frame_mask

    def _diagonals_intersection(self, corners_2d: np.ndarray) -> np.ndarray:
        # a projective map preserves where the diagonals cross, but not the average of the corners
        homogeneous = np.hstack((corners_2d, np.ones((4, 1))))
        center = np.cross(np.cross(homogeneous[0], homogeneous[2]), np.cross(homogeneous[1], homogeneous[3]))
        return center[:2] / center[2]

    def _generate_observations(self, frame_mask: np.ndarray, visible_features: list[VisibleFeature]) -> list[core.FrameObservation]:
        observations = []
        mask_h, mask_w = frame_mask.shape

        visible_ids = set(np.unique(frame_mask))

        for visible_feature in visible_features:
            id = visible_feature.feature.feature_id

            if id in visible_ids:
                center = self._diagonals_intersection(visible_feature.corners_2d)
                x = int(np.floor(center[0]))
                y = int(np.floor(center[1]))
                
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
            visible_features = self._get_sorted_visible_features(camera_pose)
            frame, frame_mask = self._get_frame_feature_mask(visible_features)
            frame_obs = self._generate_observations(frame_mask, visible_features)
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
    traj = trajectory_generators.SpiralTrajectory(fps,
                                                  radius=12.0,
                                                  y_start=-10.0,
                                                  y_end=10.0,
                                                  revolutions=2,
                                                  angular_velocity_degree=20.0).generate()
    # traj = trajectory_generators.RotateSquareTrajectory(fps, velocity=3.0, 
    #                                                     turn_duration=3.0, 
    #                                                     forward_duration=4.0, 
    #                                                     rx_degree=20, 
    #                                                     ry_degree=15, 
    #                                                     rz_degree=0).generate()
    keyframe_obs = keyframe_matcher.KeyframeMatcher(step=5)
    simulator = Simulator(camera, world, traj, keyframe_obs)
    
    out_dir = Path(__file__).resolve().parent / "out"
    simulator.run(out_dir, fps)

if __name__ == "__main__":
    main()