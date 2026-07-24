import cv2
import numpy as np
import json
import math
from pathlib import Path
import dataclasses
from dataclasses import dataclass
from abc import ABC, abstractmethod
import scene
import trajectory_generators
from typing import Any, Dict

class Camera:
    def __init__(self, fx: float, fy: float, cx: float, cy: float, width: int, height: int) -> None:
        self.fx = fx
        self.fy = fy
        self.cx = cx
        self.cy = cy
        self.width = width
        self.height = height
        self.K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)

    def project(self, points_3d: np.ndarray, camera_pose: trajectory_generators.CameraPose) -> np.ndarray:
        R_local = camera_pose.R_world.T
        T_local = -R_local@camera_pose.t_world
        RT = np.hstack((R_local, T_local))
        P = self.K @ RT
        ones = np.ones((points_3d.shape[0], 1), dtype=np.float64)
        points_hom = np.hstack((points_3d, ones))
        projected = (P @ points_hom.T).T
        return projected

    def get_intrinsics_dict(self) -> dict:
        return {
            "fx": float(self.fx),
            "fy": float(self.fy),
            "cx": float(self.cx),
            "cy": float(self.cy),
            "width": float(self.width),
            "height": float(self.height),
        }
    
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

class KeyframeObservationMatcher:
    def __init__(self, step: int) -> None:
        self.step = step
    
    def _match_frames(self, fobs1: FrameObservations, fobs2: FrameObservations) -> FrameObservationMatch | None:
            obs1_dict = {obs.feature_id: obs for obs in fobs1.observations}
            obs2_dict = {obs.feature_id: obs for obs in fobs2.observations}
            
            common_ids = sorted(list(set(obs1_dict.keys()).intersection(set(obs2_dict.keys()))))
            if not common_ids:
                return None
                
            pts2d_1 = [(obs1_dict[fid].x, obs1_dict[fid].y) for fid in common_ids]
            pts2d_2 = [(obs2_dict[fid].x, obs2_dict[fid].y) for fid in common_ids]
            
            return FrameObservationMatch(
                frame1_id=fobs1.frame_idx,
                frame2_id=fobs2.frame_idx,
                pts2d_1=pts2d_1,
                pts2d_2=pts2d_2
            )

    def find_matches(self, frames_observations: list[FrameObservations]) -> list[FrameObservationMatch]:
        results = []
        for i in range(0, len(frames_observations) - self.step, self.step):
            f1 = i
            f2 = i + self.step
            match = self._match_frames(frames_observations[f1], frames_observations[f2])
            if match:
                results.append(match)
        return results
    
class Simulator:
    def __init__(self, camera: Camera, 
                 world: scene.World, 
                 trajectory: list[trajectory_generators.CameraPose], 
                 key_frame_obs_matcher: KeyframeObservationMatcher):
        self.camera = camera
        self.world = world
        self.trajectory = trajectory
        self.key_frame_obs_matcher = key_frame_obs_matcher

    def _filter_framed_projections(self, hom_2d: np.ndarray, object_width: float) -> np.ndarray:
        z = hom_2d[:, 2]
        valid_z = z > 0.5 # too close to camera center is negletible.
        
        s = np.zeros_like(z)
        s[valid_z] = self.camera.fx * object_width / z[valid_z]
        valid_s = s >= 35.0 # pixel size. valid only projected objects grater than this value (object starts to be seen in horizon)
        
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

    def _draw_patch(self, frame: np.ndarray, mask: np.ndarray, feature: scene.SceneFeature, u: int, v: int, s: int) -> None:
        hs = s // 2
        y1, y2 = v - hs, v - hs + s
        x1, x2 = u - hs, u - hs + s

        patch = cv2.resize(feature.pattern, (s, s), interpolation=cv2.INTER_LINEAR)
        patch_color = cv2.cvtColor(patch, cv2.COLOR_GRAY2BGR)

        frame[y1:y2, x1:x2] = np.maximum(frame[y1:y2, x1:x2], patch_color) # testar sem isso
        mask[y1:y2, x1:x2][patch > 0] = feature.feature_id

    def _compute_sorted_projections(self, camera_pose: trajectory_generators.CameraPose) -> tuple[list, np.ndarray]:
        world_pts_3d = np.array([f.pt3d for f in self.world.features], dtype=np.float64)
        world_hom_2d = self.camera.project(world_pts_3d, camera_pose)
        valid_indices = self._filter_framed_projections(world_hom_2d, self.world.object_width)

        hom_2d_valid = world_hom_2d[valid_indices]
        z = hom_2d_valid[:, 2]

        decrecent_args = np.argsort(z)[::-1]
        sorted_indices = valid_indices[decrecent_args]

        sorted_features = [self.world.features[i] for i in sorted_indices]
        sorted_hom_2d = world_hom_2d[sorted_indices]

        return sorted_features, sorted_hom_2d

    def _apply_painters_algorithm(self, features: list, hom_2d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        hom_normalized = hom_2d[:, :2] / hom_2d[:, 2:3]
        projected_width = self.camera.fx * self.world.object_width / hom_2d[:, 2]

        frame = np.zeros((self.camera.height, self.camera.width, 3), dtype=np.uint8)
        mask = np.full((self.camera.height, self.camera.width), -1, dtype=np.int32)

        for i in range(len(features)):
            u = hom_normalized[i, 0]
            v = hom_normalized[i, 1]
            self._draw_patch(frame, mask, features[i], int(u), int(v), int(projected_width[i]))

        return frame, mask

    def generate_observations(self, camera_pose: trajectory_generators.CameraPose) -> list[FrameObservation]:
        features, hom_2d = self._compute_sorted_projections(camera_pose)
        _, mask = self._apply_painters_algorithm(features, hom_2d)
        
        visible_identifiers = np.unique(mask)
        hom_normalized = hom_2d[:, :2] / hom_2d[:, 2:3]

        observations = []
        for i in range(len(features)):
            if features[i].feature_id in visible_identifiers:
                u = hom_normalized[i, 0]
                v = hom_normalized[i, 1]
                observations.append(FrameObservation(features[i].feature_id, u, v))

        return observations

    def render_frame(self, camera_pose: trajectory_generators.CameraPose) -> np.ndarray:
        features, hom_2d = self._compute_sorted_projections(camera_pose)
        frame, _ = self._apply_painters_algorithm(features, hom_2d)
        return frame
    
    def to_traj_gt(self, frame_idx: int, camera_pose: trajectory_generators.CameraPose) -> Dict[str, Any]:
        return {
                    "frame_id": frame_idx, 
                    "R_world": camera_pose.R_world.tolist(), 
                    "C_world": camera_pose.t_world.tolist()
                }


    def run(self, output_dir: Path, fps: int) -> None:
        output_dir.mkdir(parents=True, exist_ok=True)
        with open(output_dir / "camera_intrinsics.json", "w") as f:
            json.dump(self.camera.get_intrinsics_dict(), f, indent=1)

        with open(output_dir / "trajectory_gt.json", "w") as f:
            trajectory_gt = [self.to_traj_gt(idx, camera_pose) for idx, camera_pose in enumerate(self.trajectory)]
            json.dump(trajectory_gt, f, indent=1)

        frames_observations: list[FrameObservations] = []
        for idx, camera_pose in enumerate(self.trajectory):
            frame_obs = self.generate_observations(camera_pose)
            frames_observations.append(FrameObservations(idx, frame_obs))
        with open(output_dir / "frames_observation_nominal.json", "w") as f:
            frames_observation_nominal = self.key_frame_obs_matcher.find_matches(frames_observations)
            matches_dict = [dataclasses.asdict(match) for match in frames_observation_nominal]
            json.dump(matches_dict, f, separators=(',', ':'))

        video_path = output_dir / "trajectory_simulation.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(
            str(video_path),
            fourcc,
            float(fps),
            (self.camera.width, self.camera.height),
        )

        for camera_pose in self.trajectory:
            frame = self.render_frame(camera_pose)
            out.write(frame)
        out.release()


def main() -> None:
    camera = Camera(fx=2400.0, fy=2400.0, cx=960.0, cy=540.0, width=1920, height=1080)
    world = scene.Scene(num_features=30000, object_width=0.5, world_boundary=50).get_world()
    fps = 30
    traj = trajectory_generators.SquareTrajectoryNonAligned(fps, velocity=4.0, turn_duration=2.0, forward_duration=4.0).generate()
    keyframe_obs = KeyframeObservationMatcher(step=7)
    simulator = Simulator(camera, world, traj, keyframe_obs)
    
    out_dir = Path(__file__).resolve().parent / "out"
    simulator.run(out_dir, fps)

if __name__ == "__main__":
    main()