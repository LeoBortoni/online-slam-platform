import cv2
import numpy as np
import json
import math
from pathlib import Path


def get_intrinsics_matrix(fx: float, fy: float, cx: float, cy: float) -> np.ndarray:
    return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)


def generate_scene(num_points: int) -> tuple[np.ndarray, np.ndarray]:
    np.random.seed(42)
    points = np.random.uniform(low=-5.0, high=15.0, size=(num_points, 3))
    points[:, 1] = np.random.uniform(low=-3.0, high=3.0, size=(num_points,))
    patterns = np.random.randint(0, 2, size=(num_points, 4, 4), dtype=np.uint8) * 255
    return points, patterns


def get_trajectory(fps: int) -> list[tuple[np.ndarray, np.ndarray]]:
    v = 2.0
    w = (math.pi / 2.0) / 2.0
    dt = 1.0 / fps
    x = 0.0
    y = 0.0
    z = 0.0
    theta = 0.0
    poses = []
    for _ in range(4):
        for _ in range(int(3.0 * fps)):
            x += v * math.sin(theta) * dt
            z += v * math.cos(theta) * dt
            poses.append((x, y, z, theta))
        for _ in range(int(2.0 * fps)):
            x += v * math.sin(theta) * dt
            z += v * math.cos(theta) * dt
            theta += w * dt
            poses.append((x, y, z, theta))
    R_t_list = []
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
        R_t_list.append((R_cw, t_cw))
    return R_t_list


def render_frame(
    width: int,
    height: int,
    points_3d: np.ndarray,
    patterns: np.ndarray,
    R_cw: np.ndarray,
    t_cw: np.ndarray,
    K: np.ndarray,
) -> np.ndarray:
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    points_c = (R_cw @ points_3d.T) + t_cw
    points_c = points_c.T
    valid_indices = points_c[:, 2] > 0.5
    points_c = points_c[valid_indices]
    original_indices = np.arange(len(points_3d))[valid_indices]
    u = (points_c[:, 0] * K[0, 0] / points_c[:, 2]) + K[0, 2]
    v = (points_c[:, 1] * K[1, 1] / points_c[:, 2]) + K[1, 2]
    s = K[0, 0] * 0.5 / points_c[:, 2]
    u_int = u.astype(np.int32)
    v_int = v.astype(np.int32)
    s_int = np.clip(s.astype(np.int32), 4, 100)
    half_s = s_int // 2
    valid_uv = (
        (u_int - half_s >= 0)
        & (u_int + half_s + 1 < width)
        & (v_int - half_s >= 0)
        & (v_int + half_s + 1 < height)
    )
    u_int = u_int[valid_uv]
    v_int = v_int[valid_uv]
    s_int = s_int[valid_uv]
    half_s = half_s[valid_uv]
    original_indices = original_indices[valid_uv]
    for i in range(len(u_int)):
        idx = original_indices[i]
        sz = s_int[i]
        hs = half_s[i]
        ui = u_int[i]
        vi = v_int[i]
        patch = cv2.resize(patterns[idx], (sz, sz), interpolation=cv2.INTER_NEAREST)
        patch_color = cv2.cvtColor(patch, cv2.COLOR_GRAY2BGR)
        y1 = vi - hs
        y2 = y1 + sz
        x1 = ui - hs
        x2 = x1 + sz
        if y1 >= 0 and y2 < height and x1 >= 0 and x2 < width:
            frame[y1:y2, x1:x2] = patch_color
    return frame


def generate_simulator_data(fps: int) -> None:
    width = 640
    height = 480
    out_dir = Path(__file__).resolve().parent / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    K = get_intrinsics_matrix(800.0, 800.0, width / 2.0, height / 2.0)
    points_3d, patterns = generate_scene(5000)
    poses = get_trajectory(fps)
    video_path = out_dir / "trajectory_simulation.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(str(video_path), fourcc, float(fps), (width, height))
    trajectory_gt = []
    for frame_idx in range(len(poses)):
        R_cw, t_cw = poses[frame_idx]
        frame = render_frame(width, height, points_3d, patterns, R_cw, t_cw, K)
        out.write(frame)
        trajectory_gt.append(
            {"frame_id": frame_idx, "R_cw": R_cw.tolist(), "t_cw": t_cw.tolist()}
        )
    out.release()
    intrinsics_data = {
        "fx": float(K[0, 0]),
        "fy": float(K[1, 1]),
        "cx": float(K[0, 2]),
        "cy": float(K[1, 2]),
        "width": float(width),
        "height": float(height),
        "trajectory": trajectory_gt,
    }
    json_path = out_dir / "camera_intrinsics.json"
    with open(json_path, "w") as f:
        json.dump(intrinsics_data, f, indent=4)


if __name__ == "__main__":
    generate_simulator_data(fps=30)
