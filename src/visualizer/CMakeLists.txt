find_package(OpenCV CONFIG REQUIRED)
find_package(fmt REQUIRED)
find_package(glog CONFIG REQUIRED)
find_package(rerun_sdk CONFIG REQUIRED)
find_package(Eigen3 CONFIG REQUIRED)

add_library(visualizer 
    online_slam_visualizer.h
    online_slam_visualizer.cpp
    rerun_renderer.h
    rerun_renderer.cpp
    outlier_filter.h
    outlier_filter.cpp
    scene.h
    )

target_include_directories(visualizer PUBLIC "./")

target_link_libraries(
  visualizer
  PUBLIC
    model
    opencv_core
    opencv_imgcodecs
    fmt::fmt
    glog::glog
    rerun_sdk
    Eigen3::Eigen
)