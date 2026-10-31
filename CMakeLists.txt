cmake_minimum_required(VERSION 3.25)

project(app)

set(CMAKE_CXX_STANDARD 23)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

add_definitions(-DNOMINMAX)
add_compile_definitions(PROJECT_ROOT_DIR="${CMAKE_SOURCE_DIR}")

include_directories(src)
enable_testing()
add_subdirectory(src)
