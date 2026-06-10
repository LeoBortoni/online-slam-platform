import cv2
import numpy as np
import json
import math
from pathlib import Path
from dataclasses import dataclass

@dataclass
class CameraPose:
    R_cw: np.ndarray
    t_cw: np.ndarray

@dataclass
class SceneFeature:
    feature_id: int
    pt3d: np.ndarray
    pattern: np.ndarray

class Camera:
    def __init__(self, fx: float, fy: float, cx: float, cy: float, width: int, height: int) -> None:
        self.fx = fx
        self.fy = fy
        self.cx = cx
        self.cy = cy
        self.width = width
        self.height = height
        self.K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)

    def project(self, points_3d: np.ndarray, camera_pose: CameraPose) -> np.ndarray:
        RT = np.hstack((camera_pose.R_cw, camera_pose.t_cw))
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

class Scene:
    def __init__(self, num_points: int) -> None:
        np.random.seed(42)
        pts = np.random.uniform(low=-50.0, high=100.0, size=(num_points, 3))
        pts[:, 1] = np.random.uniform(low=-4.0, high=4.0, size=(num_points,))
        
        patterns = np.zeros((num_points, 64, 64), dtype=np.uint8)
        for i in range(num_points):
            patch = np.zeros((64, 64), dtype=np.uint8)
            for _ in range(np.random.randint(4, 10)):
                pt1 = (np.random.randint(0, 64), np.random.randint(0, 64))
                pt2 = (np.random.randint(0, 64), np.random.randint(0, 64))
                color = int(np.random.randint(150, 255))
                thickness = np.random.randint(1, 4)
                cv2.line(patch, pt1, pt2, color, thickness)
            patterns[i] = cv2.GaussianBlur(patch, (3, 3), 0.5)
            
        features = []
        for i in range(num_points):
            features.append(SceneFeature(feature_id=i, pt3d=pts[i], pattern=patterns[i]))
        self.features = features

class TrajectoryGenerator:
    @dataclass(frozen=True)
    class KinematicState:
        x: float
        y: float
        z: float
        theta: float

    def __init__(self, fps: int, velocity: float) -> None:
        self.fps = fps
        self.velocity = velocity
        self.dt = 1.0 / fps

    def _step_kinematics(self, state: KinematicState, linear_velocity: float, angular_velocity: float) -> KinematicState:
        new_x = state.x + linear_velocity * math.sin(state.theta) * self.dt
        new_z = state.z + linear_velocity * math.cos(state.theta) * self.dt
        new_theta = state.theta + angular_velocity * self.dt
        return self.KinematicState(x=new_x, y=state.y, z=new_z, theta=new_theta)

    def _compute_camera_pose(self, state: KinematicState) -> CameraPose:
        R_wc = np.array(
            [
                [math.cos(state.theta), 0.0, math.sin(state.theta)],
                [0.0, 1.0, 0.0],
                [-math.sin(state.theta), 0.0, math.cos(state.theta)],
            ],
            dtype=np.float64,
        )
        t_wc = np.array([[state.x], [state.y], [state.z]], dtype=np.float64)
        R_cw = R_wc.T
        t_cw = -R_cw @ t_wc
        return CameraPose(R_cw=R_cw, t_cw=t_cw)

    def _move_forward(self, state: KinematicState, duration_seconds: float) -> list[KinematicState]:
        steps = int(duration_seconds * self.fps)
        segment_states = []
        current_state = state
        
        for _ in range(steps):
            current_state = self._step_kinematics(current_state, self.velocity, 0.0)
            segment_states.append(current_state)
            
        return segment_states

    def _turn(self, state: KinematicState, duration_seconds: float, turn_rate_rad: float) -> list[KinematicState]:
        steps = int(duration_seconds * self.fps)
        segment_states = []
        current_state = state
        
        for _ in range(steps):
            current_state = self._step_kinematics(current_state, self.velocity, turn_rate_rad)
            segment_states.append(current_state)
            
        return segment_states

    def generate_square_trajectory(self) -> list[CameraPose]:
        state = self.KinematicState(x=0.0, y=0.0, z=0.0, theta=0.0)
        turn_rate = (math.pi / 2.0) / 2.0
        trajectory_states = []
        
        for _ in range(4):
            states = self._turn(state, 2.0, turn_rate)
            trajectory_states.extend(states)
            state = states[-1]
            
            states = self._move_forward(state, 3.0)
            trajectory_states.extend(states)
            state = states[-1]
            
        camera_trajectory = []
        for s in trajectory_states:
            camera_trajectory.append(self._compute_camera_pose(s))
            
        return camera_trajectory

class Simulator:
    def __init__(self, camera: Camera, scene: Scene, trajectory_gen: TrajectoryGenerator) -> None:
        self.camera = camera
        self.scene = scene
        self.trajectory_gen = trajectory_gen

    def _filter_valid_projections(self, hom_2d: np.ndarray, object_width: float, near_clip_z: float) -> np.ndarray:
        z = hom_2d[:, 2]
        valid_z = z > near_clip_z
        
        s = np.zeros_like(z)
        s[valid_z] = self.camera.fx * object_width / z[valid_z]
        valid_s = s >= 35.0
        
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

    def _draw_patch(self, frame: np.ndarray, mask: np.ndarray, feature: SceneFeature, u: int, v: int, s: int) -> None:
        hs = s // 2
        patch = cv2.resize(feature.pattern, (s, s), interpolation=cv2.INTER_LINEAR)
        patch_color = cv2.cvtColor(patch, cv2.COLOR_GRAY2BGR)
        
        y1 = v - hs
        y2 = y1 + s
        x1 = u - hs
        x2 = x1 + s
        
        roi = frame[y1:y2, x1:x2]
        frame[y1:y2, x1:x2] = np.maximum(roi, patch_color)
        
        patch_mask = patch > 0
        mask_roi = mask[y1:y2, x1:x2]
        mask_roi[patch_mask] = feature.feature_id
        mask[y1:y2, x1:x2] = mask_roi

    def render_frame(self, camera_pose: CameraPose) -> tuple[np.ndarray, list[dict], np.ndarray]:
        frame = np.zeros((self.camera.height, self.camera.width, 3), dtype=np.uint8)
        mask = np.full((self.camera.height, self.camera.width), -1, dtype=np.int32)
        pts_3d = np.array([f.pt3d for f in self.scene.features], dtype=np.float64)
        
        hom_2d = self.camera.project(pts_3d, camera_pose)
        object_width = 0.5
        valid_indices = self._filter_valid_projections(hom_2d, object_width, 0.5)

        hom_2d_valid = hom_2d[valid_indices]
        z = hom_2d_valid[:, 2]
        sort_args = np.argsort(z)[::-1]
        sorted_indices = valid_indices[sort_args]
        
        hom_2d_sorted = hom_2d[sorted_indices]
        z_sorted = hom_2d_sorted[:, 2]
        u = hom_2d_sorted[:, 0] / z_sorted
        v = hom_2d_sorted[:, 1] / z_sorted
        s = self.camera.fx * object_width / z_sorted
        
        observations = []
        for i in range(len(sorted_indices)):
            orig_idx = sorted_indices[i]
            feature = self.scene.features[orig_idx]
            
            u_int = int(u[i])
            v_int = int(v[i])
            s_int = int(s[i])
            
            self._draw_patch(frame, mask, feature, u_int, v_int, s_int)
            
            center_x = u_int
            center_y = v_int
            
            if mask[center_y, center_x] == feature.feature_id:
                observations.append({
                    "id": feature.feature_id,
                    "u": float(u[i]),
                    "v": float(v[i])
                })
            
        return frame, observations, mask

    def run(self, output_dir: Path) -> None:
        output_dir.mkdir(parents=True, exist_ok=True)
        masks_dir = output_dir / "masks"
        masks_dir.mkdir(parents=True, exist_ok=True)
        
        video_path = output_dir / "trajectory_simulation.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(
            str(video_path),
            fourcc,
            float(self.trajectory_gen.fps),
            (self.camera.width, self.camera.height),
        )

        poses = self.trajectory_gen.generate_square_trajectory()
        trajectory_gt = []
        perfect_tracks = []

        for frame_idx, camera_pose in enumerate(poses):
            frame, observations, mask = self.render_frame(camera_pose)
            out.write(frame)
            
            np.save(masks_dir / f"mask_{frame_idx:04d}.npy", mask)

            trajectory_gt.append(
                {"frame_id": frame_idx, "R_cw": camera_pose.R_cw.tolist(), "t_cw": camera_pose.t_cw.tolist()}
            )

            perfect_tracks.append({"frame_id": frame_idx, "observations": observations})

        out.release()

        intrinsics_data = self.camera.get_intrinsics_dict()
        intrinsics_data["trajectory"] = trajectory_gt

        with open(output_dir / "camera_intrinsics.json", "w") as f:
            json.dump(intrinsics_data, f, indent=1)

        with open(output_dir / "perfect_tracks.json", "w") as f:
            json.dump(perfect_tracks, f, indent=1)

def main() -> None:
    camera = Camera(fx=2400.0, fy=2400.0, cx=960.0, cy=540.0, width=1920, height=1080)
    scene = Scene(num_points=5000)
    trajectory_gen = TrajectoryGenerator(fps=30, velocity=2.0)
    simulator = Simulator(camera, scene, trajectory_gen)
    out_dir = Path(__file__).resolve().parent / "out"
    simulator.run(out_dir)

if __name__ == "__main__":
    main()