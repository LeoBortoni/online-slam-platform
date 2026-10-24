find_package(OpenCV CONFIG REQUIRED)
find_package(fmt REQUIRED)
find_package(rerun_sdk CONFIG REQUIRED)
find_package(Eigen3 CONFIG REQUIRED)

add_library(visualizer 
    online_slam_visualizer.h
    online_slam_visualizer.cpp
    )

target_include_directories(visualizer PUBLIC "./")

target_link_libraries(
  visualizer
  PUBLIC
    algo
    model
    opencv_core
    fmt::fmt
    rerun_sdk
    Eigen3::Eigen
)