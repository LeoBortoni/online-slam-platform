find_package(GTest CONFIG REQUIRED)
include(GoogleTest)

find_package(OpenCV CONFIG REQUIRED)
find_package(fmt REQUIRED)
find_package(rerun_sdk CONFIG REQUIRED)
find_package(Eigen3 CONFIG REQUIRED)
find_package(nlohmann_json REQUIRED)
find_package(Ceres CONFIG REQUIRED)

add_library(algo
    camera_pose.h
    contracts/i_features_detector.h
    contracts/i_frame_processor.h
    converters.h
    core.h
    features/features_detector.cpp
    features/features_detector.h
    features/features_matcher.cpp
    features/features_matcher.h
    frame_processor.cpp
    frame_processor.h
    intrinsics.cpp
    intrinsics.h
    metrics/reproj_error.cpp
    metrics/reproj_error.h
    odometry/two_view_reconstruction.h
    odometry/two_view_reconstruction.cpp
    odometry/triangulator.cpp
    odometry/pose_guesser.cpp
    odometry/pose_guesser.h
    odometry/triangulator.h
    odometry/pnp.h
    odometry/pnp.cpp
    odometry/keyframe_selector.h
    odometry/keyframe_selector.cpp
    odometry/refine_points.h
    odometry/refine_points.cpp
    scene_graph/relocalizer.h
    scene_graph/relocalizer.cpp
    scene_graph/world.h
    scene_graph/world.cpp
    scene_graph/first_node_computer.h
    scene_graph/first_node_computer.cpp
    scene_graph/node_sequence_localizer.h
    scene_graph/node_sequence_localizer.cpp
    scene_graph/world_sequence_builder.h
    scene_graph/world_sequence_builder.cpp
    scene_graph/graph_node_refiner.h
    scene_graph/graph_node_refiner.cpp
    scene_graph/localizer.h
    scene_graph/localizer.cpp
    scene_graph/triangulate_new_tracks.h
    scene_graph/triangulate_new_tracks.cpp
    scene_graph/track_at.h
    key_match_selector.cpp
    key_match_selector.h
    log_node_error.h
    frames_observation.h
    )

target_link_libraries(
  algo
  PUBLIC
    core
    opencv_core
    opencv_imgcodecs
    opencv_imgproc
    opencv_videoio
    opencv_highgui
    opencv_features2d
    opencv_calib3d
    fmt::fmt
    Eigen3::Eigen
    nlohmann_json::nlohmann_json
    Ceres::ceres
)

add_executable(algo_tests
               camera_pose_test.cpp
               metrics/reproj_error_test.cpp
               scene_graph/world_test.cpp)

target_link_libraries(
  algo_tests
  PUBLIC
    algo
    GTest::gmock_main
)

gtest_discover_tests(algo_tests DISCOVERY_TIMEOUT 60)