import core

import numpy as np

class Camera:
    def __init__(self, fx: float, fy: float, cx: float, cy: float, width: int, height: int) -> None:
        self.fx = fx
        self.fy = fy
        self.cx = cx
        self.cy = cy
        self.width = width
        self.height = height
        self.K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)

    def project(self, points_3d: np.ndarray, camera_pose: core.CameraPose) -> np.ndarray:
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