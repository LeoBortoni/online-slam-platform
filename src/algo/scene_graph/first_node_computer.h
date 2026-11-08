#pragma once

#include <optional>
#include <vector>

#include "algo/core.h"
#include "algo/intrinsics.h"
#include "algo/scene_graph/world.h"
#include "algo/frames_observation.h"

namespace algo
{
    class FirstNodeComputer
    {
    public:
        explicit FirstNodeComputer(size_t min_number_3dpts = 9)
            : min_number_3dpts_(min_number_3dpts) {}

        struct InitialNodes
        {
            Node node1;
            Node node2;
            std::vector<NovelTrack> tracks;
        };

        std::optional<InitialNodes> ComputeNodes(const Intrinsics &intrinsics,
                                                 const FramesObsevationMatches &obs);

    private:
        size_t min_number_3dpts_;
    };
}
