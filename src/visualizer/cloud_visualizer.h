#pragma once

#include <rerun.hpp>
#include <optional>

#include "algo/scene_graph/scene_graph.h"
#include "algo/track/track_repository.h"
#include "algo/core.h"

namespace visualizer
{
    void PlotReconstruction(const algo::SceneGraph *graph, const algo::TrackRepository *repo, const algo::Intrinsics &intrinsics, rerun::RecordingStream *rec_ptr = nullptr);
}