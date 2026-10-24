add_library(services
            contracts/i_frame_provider.h
            video_frame_provider.h
            video_frame_provider.cpp)

target_link_libraries(
  services
  PUBLIC
    algo
)
