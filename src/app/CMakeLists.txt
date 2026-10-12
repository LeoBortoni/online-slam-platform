find_package(CLI11 CONFIG REQUIRED)

add_library(command_parser
    command_parser.h
    command_parser.cpp)

target_link_libraries(
  command_parser
  PUBLIC
    CLI11::CLI11)

add_executable(app main.cpp)

target_link_libraries(
  app
  PUBLIC
    algo
    visualizer
    services
    command_parser)

add_executable(app_simulator main_simulator.cpp)

target_link_libraries(
  app_simulator
  PUBLIC
    algo
    visualizer
    services
    command_parser)

set_target_properties(app app_simulator
    PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
