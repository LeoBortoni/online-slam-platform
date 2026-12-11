#pragma once

#include <optional>
#include <vector>

#include "algo/core.h"
#include "algo/intrinsics.h"
#include "algo/scene_graph/world.h"
#include "algo/frames_observation.h"

namespace algo
{
    struct InitialNodes
    {
        Node node1;
        Node node2;
        std::vector<NovelTrack> tracks;
    };

    std::optional<InitialNodes> ComputeFirstNodes(const Intrinsics &intrinsics,
                                                  const FramesObsevationMatches &obs);
}
