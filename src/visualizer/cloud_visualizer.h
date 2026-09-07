#pragma once

#include <rerun.hpp>
#include <optional>

#include "algo/scene_graph/scene_graph.h"
#include "algo/services/track_services.h"
#include "algo/core.h"

namespace visualizer
{
    void PlotReconstruction(const algo::SceneGraph *graph, const algo::TrackServices *track_services, const algo::Intrinsics &intrinsics, rerun::RecordingStream *rec_ptr = nullptr);
}