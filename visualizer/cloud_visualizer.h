#pragma once

#include "core.h"
#include "tracker.h"

namespace visualizer
{
    void PlotReconstruction(const algo::ReconstructionMap &recon_map, const algo::Intrinsics &intrinsics);
}