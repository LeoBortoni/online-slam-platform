import matplotlib

matplotlib.use("Qt5Agg")
import json
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from pathlib import Path


def load_estimated_trajectory(
    filepath: Path,
) -> tuple[list[float], list[float], list[float]]:
    with open(filepath, "r") as f:
        data = json.load(f)

    x_vals = []
    y_vals = []
    z_vals = []

    for node in data.get("nodes", []):
        c_w_list = node["C_w"]

        x_vals.append(float(c_w_list[0]))
        y_vals.append(float(c_w_list[1]))
        z_vals.append(float(c_w_list[2]))

    return x_vals, y_vals, z_vals


def load_ground_truth_trajectory(
    filepath: Path,
) -> tuple[list[float], list[float], list[float]]:
    with open(filepath, "r") as f:
        data = json.load(f)

    x_vals = []
    y_vals = []
    z_vals = []

    for frame in data.get("trajectory", []):
        R_cw = np.array(frame["R_cw"], dtype=np.float64)
        t_cw = np.array(frame["t_cw"], dtype=np.float64)

        C_w = -R_cw.T @ t_cw

        x_vals.append(float(C_w[0, 0]))
        y_vals.append(float(C_w[1, 0]))
        z_vals.append(float(C_w[2, 0]))

    return x_vals, y_vals, z_vals


def set_axes_equal(ax: Axes3D) -> None:
    x_limits = ax.get_xlim3d()
    y_limits = ax.get_ylim3d()
    z_limits = ax.get_zlim3d()

    x_range = abs(x_limits[1] - x_limits[0])
    x_middle = np.mean(x_limits)
    y_range = abs(y_limits[1] - y_limits[0])
    y_middle = np.mean(y_limits)
    z_range = abs(z_limits[1] - z_limits[0])
    z_middle = np.mean(z_limits)

    plot_radius = 0.5 * max([x_range, y_range, z_range])

    ax.set_xlim3d([x_middle - plot_radius, x_middle + plot_radius])
    ax.set_ylim3d([y_middle - plot_radius, y_middle + plot_radius])
    ax.set_zlim3d([z_middle - plot_radius, z_middle + plot_radius])


def plot_trajectories_iteratively(est_path: Path, gt_path: Path) -> None:
    est_x, est_y, est_z = load_estimated_trajectory(est_path)
    gt_x, gt_y, gt_z = load_ground_truth_trajectory(gt_path)

    fig = plt.figure(figsize=(14, 6))

    ax1 = fig.add_subplot(1, 2, 1, projection="3d")
    ax1.plot(est_x, est_y, est_z, alpha=0.0)
    set_axes_equal(ax1)
    ax1.set_title("Estimated Trajectory")
    ax1.set_xlabel("X")
    ax1.set_ylabel("Y")
    ax1.set_zlabel("Z")

    ax2 = fig.add_subplot(1, 2, 2, projection="3d")
    ax2.plot(gt_x, gt_y, gt_z, alpha=0.0)
    set_axes_equal(ax2)
    ax2.set_title("Ground Truth Trajectory")
    ax2.set_xlabel("X")
    ax2.set_ylabel("Y")
    ax2.set_zlabel("Z")

    plt.tight_layout()

    max_len = max(len(est_x), len(gt_x))

    for i in range(max_len):
        if i < len(est_x) - 1:
            ax1.plot(
                est_x[i : i + 2],
                est_y[i : i + 2],
                est_z[i : i + 2],
                marker="o",
                markersize=2,
                color="blue",
            )

        if i < len(gt_x) - 1:
            ax2.plot(
                gt_x[i : i + 2],
                gt_y[i : i + 2],
                gt_z[i : i + 2],
                marker="o",
                markersize=2,
                color="green",
            )

    plt.show()


if __name__ == "__main__":
    base_dir = Path(__file__).resolve().parent / "out"
    est_file = base_dir / "graph_result.json"
    gt_file = base_dir / "camera_intrinsics.json"
    plot_trajectories_iteratively(est_file, gt_file)
