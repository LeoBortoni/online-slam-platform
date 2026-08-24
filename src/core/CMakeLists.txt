find_package(glog CONFIG REQUIRED)

add_library(core
    logging_init.h
    logging_init.cpp
    )

target_link_libraries(
  core
  PUBLIC
    glog::glog
)
