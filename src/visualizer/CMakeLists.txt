find_package(OpenCV CONFIG REQUIRED)
find_package(fmt REQUIRED)
find_package(rerun_sdk CONFIG REQUIRED)
find_package(Eigen3 CONFIG REQUIRED)

add_library(visualizer 
    cloud_visualizer.h
    cloud_visualizer.cpp
    cloud_visualizer_2.h
    cloud_visualizer_2.cpp
    video_matches.h
    video_matches.cpp
    )

target_include_directories(visualizer PUBLIC "./")

target_link_libraries(
  visualizer
  PUBLIC
    algo
    opencv_core
    fmt::fmt
    rerun_sdk
    Eigen3::Eigen
)