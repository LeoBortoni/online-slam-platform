find_package(CLI11 CONFIG REQUIRED)

add_library(command_parser
    command_parser.h
    command_parser.cpp)

target_link_libraries(
  command_parser
  PUBLIC
    CLI11::CLI11)

add_executable(app_online_slam main_online_slam.cpp)

target_link_libraries(
  app_online_slam
  PUBLIC
    model
    visualizer
    command_parser)

set_target_properties(app_online_slam
    PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
