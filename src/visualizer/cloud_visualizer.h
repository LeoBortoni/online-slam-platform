#pragma once

#include "algo/core.h"
#include "algo/tracker.h"

namespace visualizer
{
    void PlotReconstruction(const algo::ReconstructionMap &recon_map, const algo::Intrinsics &intrinsics);
}