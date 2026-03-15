find_package(GTest CONFIG REQUIRED)
include(GoogleTest)

find_package(OpenCV CONFIG REQUIRED)
find_package(fmt REQUIRED)
find_package(rerun_sdk CONFIG REQUIRED)
find_package(Eigen3 CONFIG REQUIRED)

add_library(algo 
    video_processor.h
    video_processor.cpp
    core.h
    keypoints_matcher.h
    keypoints_matcher.cpp
    i_intrinsics_estimator.h
    intrinsics_estimator.cpp
    i_features_detector.h
    features_detector.cpp
    tracker.cpp
    tracker.h
    metrics/reproj_error.h
    metrics/reproj_error.cpp
    )

target_include_directories(algo PUBLIC "./")

target_link_libraries(
  algo
  PUBLIC
    opencv_core
    opencv_imgcodecs
    opencv_imgproc
    opencv_videoio
    opencv_highgui
    opencv_features2d
    opencv_calib3d
    fmt::fmt
    Eigen3::Eigen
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