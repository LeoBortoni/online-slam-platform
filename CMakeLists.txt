cmake_minimum_required(VERSION 3.24)

project(app)

set(CMAKE_CXX_STANDARD 23)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

add_definitions(-DNOMINMAX)

add_subdirectory(algo)
add_subdirectory(visualizer)

add_executable(app main.cpp)

target_link_libraries(
  app
  PUBLIC 
    algo
    visualizer)
    