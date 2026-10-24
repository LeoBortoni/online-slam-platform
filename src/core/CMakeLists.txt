find_package(glog CONFIG REQUIRED)
find_package(asio CONFIG REQUIRED)

add_library(core
    logging_init.h
    logging_init.cpp
    observable.h
    )

target_link_libraries(
  core
  PUBLIC
    glog::glog
    asio::asio
)
