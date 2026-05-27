#pragma once

#include <string>
#include "algo/scene_graph/scene_graph.h"

namespace services
{
    void SerializeGraph(const algo::SceneGraph *graph, const std::string &output_filepath);
}