cmake_minimum_required(VERSION 3.25)

project(app)

set(CMAKE_CXX_STANDARD 23)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

add_definitions(-DNOMINMAX)

include_directories(src)
add_subdirectory(src)

add_executable(app main.cpp)

target_link_libraries(
  app
  PUBLIC 
    algo
    visualizer
    services)
    