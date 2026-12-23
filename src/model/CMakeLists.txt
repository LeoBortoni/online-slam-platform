add_library(model
    online_slam_model.h
    online_slam_model.cpp
    slam_snapshot.h
    slam_state.h
    world_update.h
    world_update.cpp
    )

target_link_libraries(
  model
  PUBLIC
    core
    algo
    controller
    services
)
