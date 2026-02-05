cmake_minimum_required(VERSION 3.24)

project(cv_cpp)

set(CMAKE_CXX_STANDARD 23)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(OpenCV CONFIG REQUIRED)
find_package(fmt REQUIRED)

add_executable(cv_cpp 
    main.cpp 
    algo/video_processor.h 
    algo/core.h
    algo/keypoints_matcher.h
    algo/keypoints_matcher.cpp)
target_include_directories(cv_cpp PUBLIC "./")

target_link_libraries(
  cv_cpp
  PRIVATE
    opencv_core
    opencv_imgcodecs
    opencv_imgproc
    opencv_videoio
    opencv_highgui
    opencv_features2d
    fmt::fmt
)
