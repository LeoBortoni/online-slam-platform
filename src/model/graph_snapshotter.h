#pragma once

#include "algo/scene_graph/world.h"
#include "model/graph_snapshot.h"

namespace model
{
    GraphSnapshot TakeGraphSnapshot(const algo::World &world);
}
