find_package(nlohmann_json REQUIRED)

add_library(services 
            load_simulator.h
            serializer.h 
            serializer.cpp)

target_link_libraries(
  services
  PUBLIC
    algo
    nlohmann_json::nlohmann_json
)