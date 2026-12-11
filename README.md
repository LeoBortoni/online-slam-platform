<div align="center">

# 3d-reconstruction-cpp

**Monocular visual SLAM, written from scratch in C++23 while working through Hartley & Zisserman's _Multiple View Geometry_.**

![C++23](https://img.shields.io/badge/C%2B%2B-23-00599C?logo=cplusplus&logoColor=white)
![CMake + vcpkg](https://img.shields.io/badge/build-CMake%20%2B%20vcpkg-064F8C?logo=cmake&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4-5C3EE8?logo=opencv&logoColor=white)
![Ceres](https://img.shields.io/badge/Ceres-Solver-2E7D32)
![Rerun](https://img.shields.io/badge/viewer-Rerun%200.29-111111)
![Platform](https://img.shields.io/badge/platform-Windows-0078D6)

<img src="docs/media/kitti00.gif" alt="Online SLAM on KITTI sequence 00, shown in the Rerun viewer" width="100%">

<sub>KITTI odometry sequence 00 (frames 0–1550), processed one frame at a time and streamed to <a href="https://rerun.io">Rerun</a>; the recording is replayed at about 9× real time. Top: the input video. Bottom: camera path (green), keyframes (blue), map points seen by the newest keyframe (orange); the rest of the map is hidden for clarity.</sub>

</div>

## About

An incremental Structure-from-Motion / monocular SLAM pipeline, built to understand the geometry rather than to ship a library. Each step (matching, keyframe selection, two-view geometry, triangulation, PnP, bundle adjustment) is a small component you can read next to the chapter it comes from.

A Python simulator renders synthetic videos with exact ground truth, so every change is measured instead of eyeballed. Real footage (KITTI) checks that it also works outside the simulator.

**Goals**

- Learn multi-view geometry by implementing it end to end, on top of OpenCV, Eigen and Ceres primitives.
- Validate every component against ground truth before trusting it on real video.
- Grow into a complete monocular SLAM system: relocalization, loop closure, global bundle adjustment.

## Features

| Component                   | Implementation                                                                                                                                                                           |
| --------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Feature detection**       | ORB, 2000 keypoints per frame                                                                                                                                                            |
| **Feature matching**        | Brute-force Hamming matching, Lowe ratio test (0.8), fundamental-matrix RANSAC against outliers                                                                                          |
| **Keyframe selection**      | Parallax measured as the median residual of a least-squares homography: rotation is absorbed, translation is not. A track-decay guard forces a keyframe before the shared tracks run out |
| **Two-view bootstrap**      | Essential matrix + `recoverPose`, triangulation with depth and reprojection checks. Retries on new frames until a pair initializes                                                       |
| **Tracking**                | PnP RANSAC on the map points of the previous keyframe, then triangulation of the new tracks                                                                                              |
| **Local bundle adjustment** | Ceres: each new keyframe's pose and the points it sees are refined against all their observations, with the other keyframes fixed                                                        |
| **Map**                     | `World`: keyframes and tracks, with observations kept in sync on both sides                                                                                                              |
| **Online architecture**     | Frames processed one at a time by a state machine (initializing, running, lost). Map snapshots are published to the viewer on its own thread (standalone asio)                           |
| **Visualization**           | Rerun: camera frustum with the live image, trajectory, map points, tracked points, statistics                                                                                            |
| **Simulator**               | Synthetic scenes and camera trajectories rendered to video, with ground-truth poses, 3D points and per-frame 2D feature positions                                                        |

## Results

| Sequence               | Frames | Keyframes | Tracking   | Accuracy                                                         |
| ---------------------- | -----: | --------: | ---------- | ---------------------------------------------------------------- |
| Simulator: square loop |    840 |       144 | never lost | ATE 0.11% of the path length                                     |
| Simulator: spiral      |   1080 |       167 | never lost | ATE 0.08% of the path length                                     |
| KITTI 00 (real, 10 Hz) |   4541 |      2366 | never lost | not measured; no loop closure yet, so scale and drift accumulate |

<sub>ATE: RMS distance between the estimated keyframe positions and the ground truth after a similarity alignment (Umeyama), as a percentage of the path length.</sub>

<img src="docs/media/trajectory_vs_ground_truth.png" alt="Estimated keyframe positions over the simulator's ground-truth paths" width="100%">

<img src="docs/media/kitti00_full_map.jpg" alt="The whole KITTI 00 run seen from above in Rerun: the camera path of the whole run" width="100%">

<sub>All of KITTI 00 seen from above at the end of the run: 4541 frames, 2366 keyframes, 680k map points (hidden here, only the camera path is drawn). Without loop closure, streets driven more than once do not line up.</sub>

## Simulator: synthetic video with ground truth

<img src="docs/media/simulator_ground_truth.gif" alt="Simulator: ground-truth scene and camera path, next to the rendered frame with the ground-truth feature positions" width="100%">

<sub>Left: the ground-truth scene, the camera path (gold) and the features visible in the current frame. Right: the rendered frame, with the ground-truth pixel position of every visible feature (same colours).</sub>

The simulator (`simulator/`) scatters textured planar patches at random positions and orientations in a volume, moves a pinhole camera along a trajectory and renders every frame. Because it generated the scene, it knows the answer: the camera pose of every frame, the 3D position of every patch, and where each visible patch lands in each image. The pipeline's output can be compared against that ground truth.

```python
# simulator/simulator.py
camera = cm.Camera(fx=2400.0, fy=2400.0, cx=960.0, cy=540.0, width=1920, height=1080)
world = scene.Scene(num_features=30000, object_width=0.5, world_boundary=50).get_world()
traj = trajectory_generators.SpiralTrajectory(30, radius=12.0, y_start=-10.0, y_end=10.0,
                                              revolutions=2, angular_velocity_degree=20.0).generate()
Simulator(camera, world, traj, keyframe_matcher.KeyframeMatcher(step=5)).run(out_dir, fps=30)
```

- Outputs: the video, `camera_intrinsics.json`, the ground-truth feature positions of every frame (`f_obs/frames_observations.json`) and ground-truth matches between frames (`f_obs_matches_nominal.json`). The trajectory generator returns the exact camera poses.
- Trajectories: `PlanarSquareTrajectory`, `RotateSquareTrajectory`, `SpiralTrajectory`. The scene is seeded, so the same parameters always render the same video.

The SLAM pipeline running on two simulated videos:

<table>
<tr>
<td width="50%"><img src="docs/media/slam_spiral.gif" alt="SLAM on the simulated spiral video"></td>
<td width="50%"><img src="docs/media/slam_square.gif" alt="SLAM on the simulated square-loop video"></td>
</tr>
<tr>
<td align="center"><sub>Spiral: 1080 frames, 2 revolutions</sub></td>
<td align="center"><sub>Square loop: 840 frames</sub></td>
</tr>
</table>

## How it works

```mermaid
flowchart LR
    V["Video frame"] --> P["FrameProcessor<br/>undistort + ORB"]
    P --> S["KeyMatchSelector<br/>ratio test + F-RANSAC<br/>homography parallax"]
    S -- "first keyframe pair" --> I["Two-view bootstrap<br/>essential matrix + triangulation"]
    S -- "next keyframes" --> T["PnP RANSAC<br/>+ new tracks"]
    T --> BA["Local bundle adjustment<br/>(Ceres)"]
    I --> W[("World<br/>keyframes + tracks")]
    BA --> W
    W --> R["Rerun viewer"]
```

| Stage                             | Code                                                                                                                                     |
| --------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------- |
| Features and matching             | [`src/algo/features/`](src/algo/features/)                                                                                               |
| Keyframe selection                | [`key_match_selector.cpp`](src/algo/key_match_selector.cpp), [`odometry/keyframe_selector.cpp`](src/algo/odometry/keyframe_selector.cpp) |
| Relative pose, triangulation, PnP | [`src/algo/odometry/`](src/algo/odometry/)                                                                                               |
| Map and local bundle adjustment   | [`src/algo/scene_graph/`](src/algo/scene_graph/)                                                                                         |
| Online state machine              | [`src/model/online_slam_model.cpp`](src/model/online_slam_model.cpp)                                                                     |
| Rerun visualization               | [`src/visualizer/online_slam_visualizer.cpp`](src/visualizer/online_slam_visualizer.cpp)                                                 |

## Build and run

Tested on Windows 11 with MSVC. The CMake presets are Windows-only for now.

**Requirements**

- Visual Studio 2022 or newer, with the MSVC v143 toolset 14.44 (the presets pin it).
- CMake 3.25+ and Ninja.
- [vcpkg](https://github.com/microsoft/vcpkg), with the environment variable `VCPKG_USER` set to its root (the presets read `$env{VCPKG_USER}`). `CMakePresets.json` also points vcpkg at Visual Studio 2022 Community (`VCPKG_VISUAL_STUDIO_PATH`); edit it if yours is installed elsewhere.
- The Rerun viewer 0.29.2 on the `PATH`. The app starts it: `pip install rerun-sdk==0.29.2`.
- Python 3.10+ for the simulator.
- [Git LFS](https://git-lfs.com): the KITTI video in `assets/` is stored with LFS.

**Build** (from a shell with the MSVC environment, e.g. after `vcvars64.bat -vcvars_ver=14.44`)

```powershell
git lfs install
cmake --preset windows-release
cmake --build --preset windows-release
```

The first configure builds every dependency through vcpkg (OpenCV with contrib and FFmpeg, Ceres, glog, Rerun SDK, ...), which takes a while.

**Run on KITTI 00** (the video and its intrinsics are in `assets/`; run from the repository root)

```powershell
out\build\windows-release\app_online_slam.exe --config config/config-real-video.ini --video assets/video.mp4 --intrinsics assets/video.json
```

**Run on a simulated video**

```powershell
python -m venv .venv
.venv\Scripts\pip install numpy opencv-python matplotlib
mkdir simulator\out\f_obs
.venv\Scripts\python simulator\simulator.py
out\build\windows-release\app_online_slam.exe
```

Without arguments the app reads `config/config.ini`, which points at `simulator/out/`. Any `--flag` overrides the file: `--video`, `--intrinsics`, `--features`, `--min-homography-error-px`, `--max-track-loss`, `--refine`. Set `RERUN=off` to run without the viewer. Logs go to `logs/`.

**Tests**

```powershell
out\build\windows-release\src\algo\algo_tests.exe
```

## Repository layout

```
src/
  algo/         features, keyframe selection, odometry (pose, triangulation, PnP, refinement), scene graph
  model/        online SLAM state machine and map snapshots
  visualizer/   Rerun visualization
  services/     video frame provider
  controller/   tracking-loss rule: no keyframe within 30 frames means lost
  core/         observable (publish/subscribe on asio executors), logging
  app/          app_online_slam and its command line
simulator/      synthetic scenes, trajectories and video rendering (Python)
config/         run configurations
assets/         KITTI 00 video and its intrinsics
```

## Roadmap

- [ ] Relocalization after tracking is lost (interface in place, not implemented)
- [ ] Loop closure and global bundle adjustment
- [ ] Learned features and matching (SuperPoint + LightGlue)
- [ ] Optical-flow feature tracking
- [ ] Scale-drift handling on real footage
- [ ] Speed on long runs: every frame publishes a full copy of the map (KITTI 00: the first 1000 frames take 2.5 min, all 4541 take 68 min)
- [ ] More tests, Linux build

## References

- R. Hartley, A. Zisserman. _Multiple View Geometry in Computer Vision_, 2nd ed. Cambridge University Press, 2004.
- E. Rublee, V. Rabaud, K. Konolige, G. Bradski. ORB: an efficient alternative to SIFT or SURF. ICCV 2011.
- D. G. Lowe. Distinctive image features from scale-invariant keypoints. IJCV 2004.
- R. Mur-Artal, J. M. M. Montiel, J. D. Tardós. ORB-SLAM: a versatile and accurate monocular SLAM system. IEEE T-RO 2015.
- A. Geiger, P. Lenz, R. Urtasun. Are we ready for autonomous driving? The KITTI vision benchmark suite. CVPR 2012. The KITTI data in `assets/` and in the GIFs is licensed under [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/).
- [Rerun](https://rerun.io) for visualization.
