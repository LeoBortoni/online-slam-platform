add_library(model
    graph_snapshot.h
    graph_snapshotter.h
    graph_snapshotter.cpp
    online_slam_model.h
    online_slam_model.cpp
    slam_snapshot.h
    slam_state.h
    )

target_link_libraries(
  model
  PUBLIC
    core
    algo
    controller
    services
)
