add_library(controller INTERFACE
    i_controller.h
    keyframe_controller.h
    relocalizer_controller.h
    )

target_link_libraries(
  controller
  INTERFACE
    algo
)
