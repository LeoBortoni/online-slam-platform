import cv2
import numpy as np
import json
import math
import os


def get_intrinsics_matrix(fx: float, fy: float, cx: float, cy: float) -> np.ndarray:
    return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)


def generate_scene(num_points: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    np.random.seed(42)
    points = np.random.uniform(low=-10.0, high=10.0, size=(num_points, 3))
    colors = np.random.randint(low=50, high=255, size=(num_points, 3))
    sizes = np.random.randint(low=4, high=12, size=(num_points,))
    return points, colors, sizes


def euler_to_rotation_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    Rx: np.ndarray = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, math.cos(roll), -math.sin(roll)],
            [0.0, math.sin(roll), math.cos(roll)],
        ],
        dtype=np.float64,
    )
    Ry: np.ndarray = np.array(
        [
            [math.cos(pitch), 0.0, math.sin(pitch)],
            [0.0, 1.0, 0.0],
            [-math.sin(pitch), 0.0, math.cos(pitch)],
        ],
        dtype=np.float64,
    )
    Rz: np.ndarray = np.array(
        [
            [math.cos(yaw), -math.sin(yaw), 0.0],
            [math.sin(yaw), math.cos(yaw), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    return Rz @ Ry @ Rx


def get_pose(frame_idx: int, total_frames: int) -> tuple[np.ndarray, np.ndarray]:
    progress: float = frame_idx / total_frames
    side_progress: float = (progress * 4.0) % 1.0
    side: int = int(progress * 4.0)

    x: float = 0.0
    y: float = 0.0

    if side == 0:
        x = side_progress * 4.0 - 2.0
        y = -2.0
    elif side == 1:
        x = 2.0
        y = side_progress * 4.0 - 2.0
    elif side == 2:
        x = 2.0 - side_progress * 4.0
        y = 2.0
    elif side == 3:
        x = -2.0
        y = 2.0 - side_progress * 4.0

    z: float = math.sin(progress * math.pi * 2.0) * 1.5 + 5.0

    roll: float = math.sin(progress * math.pi * 4.0) * 0.05
    pitch: float = math.cos(progress * math.pi * 4.0) * 0.05
    yaw: float = math.sin(progress * math.pi * 2.0) * 0.05

    t: np.ndarray = np.array([[x], [y], [z]], dtype=np.float64)
    R: np.ndarray = euler_to_rotation_matrix(roll, pitch, yaw)
    return R, t


def render_frame(
    width: int,
    height: int,
    points_3d: np.ndarray,
    colors: np.ndarray,
    sizes: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
    K: np.ndarray,
) -> np.ndarray:
    frame: np.ndarray = np.zeros((height, width, 3), dtype=np.uint8)

    points_c: np.ndarray = (R @ points_3d.T) + t
    points_c = points_c.T

    valid_indices: np.ndarray = points_c[:, 2] > 0.1
    points_c = points_c[valid_indices]

    original_indices = np.arange(len(points_3d))[valid_indices]

    u: np.ndarray = (points_c[:, 0] * K[0, 0] / points_c[:, 2]) + K[0, 2]
    v: np.ndarray = (points_c[:, 1] * K[1, 1] / points_c[:, 2]) + K[1, 2]

    u_int: np.ndarray = u.astype(np.int32)
    v_int: np.ndarray = v.astype(np.int32)

    valid_uv: np.ndarray = (
        (u_int >= 15) & (u_int < width - 15) & (v_int >= 15) & (v_int < height - 15)
    )
    u_int = u_int[valid_uv]
    v_int = v_int[valid_uv]
    original_indices = original_indices[valid_uv]

    for i in range(len(u_int)):
        idx = original_indices[i]
        color = tuple(int(c) for c in colors[idx])
        inv_color = (255 - color[0], 255 - color[1], 255 - color[2])
        s = int(sizes[idx])

        cv2.rectangle(
            frame, (u_int[i] - s, v_int[i] - s), (u_int[i] + s, v_int[i] + s), color, -1
        )
        cv2.circle(frame, (u_int[i], v_int[i]), s // 2, inv_color, -1)

    return frame


def generate_simulator_data(duration_sec: int, fps: int) -> None:
    width: int = 640
    height: int = 480
    total_frames: int = duration_sec * fps

    script_dir: str = os.path.dirname(os.path.abspath(__file__))
    out_dir: str = os.path.join(script_dir, "out")
    os.makedirs(out_dir, exist_ok=True)

    K: np.ndarray = get_intrinsics_matrix(800.0, 800.0, width / 2.0, height / 2.0)
    points_3d, colors, sizes = generate_scene(3000)

    video_path: str = os.path.join(out_dir, "trajectory_simulation.mp4")
    fourcc: int = cv2.VideoWriter_fourcc(*"mp4v")
    out: cv2.VideoWriter = cv2.VideoWriter(
        video_path, fourcc, float(fps), (width, height)
    )

    trajectory_gt = []

    for frame_idx in range(total_frames):
        R: np.ndarray
        t: np.ndarray
        R, t = get_pose(frame_idx, total_frames)
        frame: np.ndarray = render_frame(
            width, height, points_3d, colors, sizes, R, t, K
        )
        out.write(frame)

        trajectory_gt.append(
            {"frame_id": frame_idx, "R_cw": R.tolist(), "t_cw": t.tolist()}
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

    json_path: str = os.path.join(out_dir, "camera_intrinsics.json")
    with open(json_path, "w") as f:
        json.dump(intrinsics_data, f, indent=4)


if __name__ == "__main__":
    generate_simulator_data(duration_sec=20, fps=30)
