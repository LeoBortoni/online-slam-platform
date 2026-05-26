#pragma once

#include "algo/scene_graph/scene_graph.h"
#include "algo/track/track_repository.h"
#include "algo/core.h"

namespace visualizer
{
    void PlotReconstruction2(const algo::SceneGraph *graph, const algo::TrackRepository *repo, const algo::Intrinsics &intrinsics);
}