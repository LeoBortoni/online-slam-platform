import cv2
import numpy as np
import json
import math
from pathlib import Path


class Camera:
    def __init__(
        self, fx: float, fy: float, cx: float, cy: float, width: int, height: int
    ) -> None:
        self.fx = fx
        self.fy = fy
        self.cx = cx
        self.cy = cy
        self.width = width
        self.height = height
        self.K = np.array(
            [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64
        )

    def project(
        self, points_3d: np.ndarray, R_cw: np.ndarray, t_cw: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        points_c = (R_cw @ points_3d.T) + t_cw
        points_c = points_c.T
        valid_z = points_c[:, 2] > 0.5
        points_c = points_c[valid_z]
        original_idx = np.arange(len(points_3d))[valid_z]
        u = (points_c[:, 0] * self.fx / points_c[:, 2]) + self.cx
        v = (points_c[:, 1] * self.fy / points_c[:, 2]) + self.cy
        s = self.fx * 0.5 / points_c[:, 2]
        u_int = u.astype(np.int32)
        v_int = v.astype(np.int32)
        s_int = np.clip(s.astype(np.int32), 4, 100)
        hs = s_int // 2
        valid_uv = (
            (u_int - hs >= 0)
            & (u_int + hs + 1 < self.width)
            & (v_int - hs >= 0)
            & (v_int + hs + 1 < self.height)
        )
        return u_int[valid_uv], v_int[valid_uv], s_int[valid_uv], original_idx[valid_uv]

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
        self.points = np.random.uniform(low=-15.0, high=25.0, size=(num_points, 3))
        self.points[:, 1] = np.random.uniform(low=-4.0, high=4.0, size=(num_points,))
        self.patterns = (
            np.random.randint(0, 2, size=(num_points, 4, 4), dtype=np.uint8) * 255
        )


class TrajectoryGenerator:
    def __init__(self, fps: int, velocity: float) -> None:
        self.fps = fps
        self.velocity = velocity
        self.turn_rate = (math.pi / 2.0) / 2.0
        self.dt = 1.0 / fps

    def generate_square_trajectory(self) -> list[tuple[np.ndarray, np.ndarray]]:
        x = 0.0
        y = 0.0
        z = 0.0
        theta = 0.0
        poses = []
        for _ in range(4):
            for _ in range(int(3.0 * self.fps)):
                x += self.velocity * math.sin(theta) * self.dt
                z += self.velocity * math.cos(theta) * self.dt
                poses.append((x, y, z, theta))
            for _ in range(int(2.0 * self.fps)):
                x += self.velocity * math.sin(theta) * self.dt
                z += self.velocity * math.cos(theta) * self.dt
                theta += self.turn_rate * self.dt
                poses.append((x, y, z, theta))

        transforms = []
        for pose in poses:
            px, py, pz, ptheta = pose
            R_wc = np.array(
                [
                    [math.cos(ptheta), 0.0, math.sin(ptheta)],
                    [0.0, 1.0, 0.0],
                    [-math.sin(ptheta), 0.0, math.cos(ptheta)],
                ],
                dtype=np.float64,
            )
            t_wc = np.array([[px], [py], [pz]], dtype=np.float64)
            R_cw = R_wc.T
            t_cw = -R_cw @ t_wc
            transforms.append((R_cw, t_cw))
        return transforms


class Simulator:
    def __init__(
        self, camera: Camera, scene: Scene, trajectory_gen: TrajectoryGenerator
    ) -> None:
        self.camera = camera
        self.scene = scene
        self.trajectory_gen = trajectory_gen

    def render_frame(self, R_cw: np.ndarray, t_cw: np.ndarray) -> np.ndarray:
        frame = np.zeros((self.camera.height, self.camera.width, 3), dtype=np.uint8)
        u, v, s, idxs = self.camera.project(self.scene.points, R_cw, t_cw)
        for i in range(len(u)):
            idx = idxs[i]
            sz = s[i]
            hs = sz // 2
            ui = u[i]
            vi = v[i]
            patch = cv2.resize(
                self.scene.patterns[idx], (sz, sz), interpolation=cv2.INTER_NEAREST
            )
            patch_color = cv2.cvtColor(patch, cv2.COLOR_GRAY2BGR)
            y1 = vi - hs
            y2 = y1 + sz
            x1 = ui - hs
            x2 = x1 + sz
            frame[y1:y2, x1:x2] = patch_color
        return frame

    def run(self, output_dir: Path) -> None:
        output_dir.mkdir(parents=True, exist_ok=True)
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

        for frame_idx, (R_cw, t_cw) in enumerate(poses):
            frame = self.render_frame(R_cw, t_cw)
            out.write(frame)
            trajectory_gt.append(
                {"frame_id": frame_idx, "R_cw": R_cw.tolist(), "t_cw": t_cw.tolist()}
            )

        out.release()

        intrinsics_data = self.camera.get_intrinsics_dict()
        intrinsics_data["trajectory"] = trajectory_gt
        json_path = output_dir / "camera_intrinsics.json"

        with open(json_path, "w") as f:
            json.dump(intrinsics_data, f, indent=4)


def main() -> None:
    camera = Camera(fx=800.0, fy=800.0, cx=320.0, cy=240.0, width=640, height=480)
    scene = Scene(num_points=8000)
    trajectory_gen = TrajectoryGenerator(fps=30, velocity=2.0)
    simulator = Simulator(camera, scene, trajectory_gen)
    out_dir = Path(__file__).resolve().parent / "out"
    simulator.run(out_dir)


if __name__ == "__main__":
    main()
