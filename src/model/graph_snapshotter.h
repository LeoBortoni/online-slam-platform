#pragma once

#include "algo/scene_graph/scene_graph.h"
#include "model/graph_snapshot.h"

namespace model
{
    GraphSnapshot TakeGraphSnapshot(const algo::SceneGraph &graph);
}
