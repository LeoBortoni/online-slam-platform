import cv2
import numpy as np
from dataclasses import dataclass
from abc import ABC, abstractmethod
import math
import matplotlib.pyplot as plt

def Ry(theta_rad: float):
    R = np.array(
            [
                [math.cos(theta_rad), 0.0, math.sin(theta_rad)],
                [0.0, 1.0, 0.0],
                [-math.sin(theta_rad), 0.0, math.cos(theta_rad)],
            ],
            dtype=np.float64,
        )
    return R

def Rx(theta_rad: float):
    R = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, math.cos(theta_rad), -1*math.sin(theta_rad)],
                [0.0, math.sin(theta_rad), math.cos(theta_rad)],
            ],
            dtype=np.float64,
        )
    return R

def Rz(theta_rad: float):
    R = np.array(
            [
                [math.cos(theta_rad), -1*math.sin(theta_rad), 0.0],
                [math.sin(theta_rad),  math.cos(theta_rad)  , 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
    return R

@dataclass
class CameraPose:
    R_world: np.ndarray
    t_world: np.ndarray

class Trajectory(ABC):
    @abstractmethod
    def generate(self) -> list[CameraPose]:
        pass

class PlanarSquareTrajectory(Trajectory):
    @dataclass(frozen=True)
    class KinematicState:
        x: float
        y: float
        z: float
        theta: float

    def __init__(self, fps: int, velocity: float, turn_duration: float = 2.0, forward_duration: float = 3.0) -> None:
        self._fps = fps
        self._velocity = velocity
        self._dt = 1.0 / fps
        self._turn_duration = turn_duration
        self._forward_duration = forward_duration

    def _step_kinematics(self, state: KinematicState, linear_velocity: float, angular_velocity: float) -> KinematicState:
        new_x = state.x + linear_velocity * math.sin(state.theta) * self._dt
        new_z = state.z + linear_velocity * math.cos(state.theta) * self._dt
        new_theta = state.theta + angular_velocity * self._dt
        return self.KinematicState(x=new_x, y=state.y, z=new_z, theta=new_theta)

    def _compute_camera_pose(self, state: KinematicState) -> CameraPose:
        """
        Camera pose result in world coordinates.
        """
        # Rotate in y-axis, because the trajectory plain is xz.
        R_world = np.array(
            [
                [math.cos(state.theta), 0.0, math.sin(state.theta)],
                [0.0, 1.0, 0.0],
                [-math.sin(state.theta), 0.0, math.cos(state.theta)],
            ],
            dtype=np.float64,
        )
        t_world = np.array([[state.x], [state.y], [state.z]], dtype=np.float64)
        return CameraPose(R_world=R_world, t_world=t_world)

    def _move_forward(self, state: KinematicState, duration_seconds: float) -> list[KinematicState]:
        steps = int(duration_seconds * self._fps)
        segment_states = []
        current_state = state
        
        for _ in range(steps):
            current_state = self._step_kinematics(current_state, self._velocity, 0.0)
            segment_states.append(current_state)
            
        return segment_states

    def _turn(self, state: KinematicState, duration_seconds: float, turn_rate_rad: float) -> list[KinematicState]:
        steps = int(duration_seconds * self._fps)
        segment_states = []
        current_state = state
        
        for _ in range(steps):
            current_state = self._step_kinematics(current_state, self._velocity, turn_rate_rad)
            segment_states.append(current_state)
            
        return segment_states

    def generate(self) -> list[CameraPose]:
        """
        Camera pose result in world coordinates.
        """
        state = self.KinematicState(x=0.0, y=0.0, z=0.0, theta=0.0)
        turn_rate = (math.pi / 2.0) / self._turn_duration # 90 degress, four times to complete a square.
        trajectory_states = []
        
        for _ in range(4):
            states = self._turn(state, self._turn_duration, turn_rate)
            trajectory_states.extend(states)
            state = states[-1]
            
            states = self._move_forward(state, self._forward_duration)
            trajectory_states.extend(states)
            state = states[-1]
            
        camera_trajectory = []
        for s in trajectory_states:
            camera_trajectory.append(self._compute_camera_pose(s))
            
        return camera_trajectory
    
class SquareTrajectoryNonAligned(Trajectory):
    def __init__(self, fps: int, velocity: float, turn_duration: float = 2.0, forward_duration: float = 3.0) -> None:
        self._planar_square_trajectory: list[CameraPose] = PlanarSquareTrajectory(fps, velocity, turn_duration, forward_duration).generate()
    
    def generate(self) -> list[CameraPose]:
        rotated_trajectory = []
        R_new = Rz(math.radians(40))
        for t in self._planar_square_trajectory:
            Ri = R_new@t.R_world
            Ti = (R_new@t.t_world)
            rotated_trajectory.append(CameraPose(R_world=Ri, t_world=Ti))
        return rotated_trajectory
    
if __name__ == "__main__":
    def plot_frustum(ax, t_world: np.ndarray, R_world: np.ndarray, scale: float = 0.5) -> None:
        local_vertices = np.array([
            [0.0, 0.0, 0.0],
            [1.0, 1.0, 2.0],
            [1.0, -1.0, 2.0],
            [-1.0, -1.0, 2.0],
            [-1.0, 1.0, 2.0]
        ]).T * scale
        
        world_vertices = R_world @ local_vertices + np.array(t_world).reshape(3, 1)
        
        edges = [
            (0, 1), (0, 2), (0, 3), (0, 4),
            (1, 2), (2, 3), (3, 4), (4, 1)
        ]
        
        for start, end in edges:
            ax.plot(
                [world_vertices[0, start], world_vertices[0, end]],
                [world_vertices[1, start], world_vertices[1, end]],
                [world_vertices[2, start], world_vertices[2, end]],
                color='blue',
                linewidth=1.0
            )

    def set_axes_equal(ax) -> None:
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

    def plot_all(traj, ax=None, color = "red"):
        ax1 = None
        if ax is None:
            fig = plt.figure(figsize=(14, 6))
            ax1 = fig.add_subplot(1, 1, 1, projection="3d")
        else:
            ax1 = ax

        trajectory_points = np.array([t.t_world for t in traj]).reshape(-1, 3)
        mean = np.mean(trajectory_points, axis=0)
        centered_points = trajectory_points - mean
        N = centered_points.shape[0]
        M = (centered_points.T @ centered_points) / N
        eigenvalues, eigenvectors = np.linalg.eig(M)

        for i in range(3):
            vec = eigenvectors[:, i]
            val = eigenvalues[i]
            length = np.sqrt(val)
            print (length)
            ax1.quiver(
                mean[0], mean[1], mean[2],
                vec[0], vec[1], vec[2],
                length=length,
                color=color,
                arrow_length_ratio=0.1,
                linewidth=2.0
            )

        U, S, Vt = np.linalg.svd(M, full_matrices=False)
        
        for i in range(3):
            vec_svd = Vt[i, :]
            val_svd = (S[i] ** 2) / N
            length_svd = np.sqrt(val_svd)
            ax1.quiver(
                mean[0], mean[1], mean[2],
                vec_svd[0], vec_svd[1], vec_svd[2],
                length=length_svd,
                color='black',
                linestyle='dashed',
                arrow_length_ratio=0.1,
                linewidth=1.5
            )
            
        ax1.plot(trajectory_points[:, 0], trajectory_points[:, 1], trajectory_points[:, 2], color=color, linewidth=2.0)

        for i,t in enumerate(traj):
            if i%100 == 0:
                plot_frustum(ax1, t.t_world, t.R_world, scale=0.8)

        set_axes_equal(ax1)
        return ax1

    traj = PlanarSquareTrajectory(30, 8, 3, 5).generate()
    ax = plot_all(traj)
    traj_rotated = SquareTrajectoryNonAligned(30, 4, 2, 4).generate()
    plot_all(traj_rotated, ax, "green")
    plt.show()
