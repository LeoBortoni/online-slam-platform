find_package(GTest CONFIG REQUIRED)
include(GoogleTest)

find_package(OpenCV CONFIG REQUIRED)
find_package(fmt REQUIRED)
find_package(rerun_sdk CONFIG REQUIRED)
find_package(Eigen3 CONFIG REQUIRED)
find_package(nlohmann_json REQUIRED)
find_package(Ceres CONFIG REQUIRED)

add_library(algo
    atlas.h
    atlas.cpp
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
    intrinsics_estimator.cpp
    intrinsics_estimator.h
    metrics/reproj_error.cpp
    metrics/reproj_error.h
    metrics/epipolar_error.h
    metrics/epipolar_error.cpp
    odometry/geometry_initializer.h
    odometry/geometry_initializer.cpp
    odometry/triangulator.cpp
    odometry/pose_guesser.cpp
    odometry/pose_guesser.h
    odometry/triangulator.h
    odometry/pnp.h
    odometry/keyframe_selector.h
    odometry/keyframe_selector.cpp
    odometry/refine_points.h
    odometry/refine_points.cpp
    points_from_matches.h
    scene_graph/scene_graph.h
    scene_graph/scene_graph.cpp
    scene_graph/scene_node.h
    scene_graph/first_node_computer.h
    scene_graph/first_node_computer.cpp
    scene_graph/node_sequence_computer.h
    scene_graph/node_sequence_computer.cpp
    scene_graph/graph_sequencer.h
    scene_graph/graph_sequencer.cpp
    scene_graph/graph_descriptor_updater.h
    scene_graph/graph_descriptor_updater.cpp
    scene_graph/graph_node_refiner.h
    scene_graph/graph_node_refiner.cpp
    repositories/frame_features_repository.cpp
    repositories/frame_features_repository.h
    repositories/track_repository.cpp
    repositories/track_repository.h
    services/feature_services.cpp
    services/feature_services.h
    services/track_services.cpp
    services/track_services.h
    key_match_selector.cpp
    key_match_selector.h
    video_processor.cpp
    video_processor.h
    video_reconstructor.cpp
    video_reconstructor.h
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
               metrics/reproj_error_test.cpp)

target_link_libraries(
  algo_tests
  PUBLIC
    algo
    GTest::gmock_main
)

gtest_discover_tests(algo_tests DISCOVERY_TIMEOUT 60)