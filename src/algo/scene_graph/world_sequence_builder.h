#pragma once

#include "algo/core.h"
#include "algo/intrinsics.h"
#include "algo/frames_observation.h"
#include "algo/scene_graph/world.h"
#include "algo/scene_graph/first_node_computer.h"
#include "algo/scene_graph/node_sequence_localizer.h"

namespace algo
{
    class WorldSequenceBuilder
    {
    public:
        WorldSequenceBuilder(const Intrinsics &intrinsics,
                             NodeSequenceLocalizer &node_sequence_localizer,
                             size_t world_min_init_tracks = 50);

        bool Add(World &world, const FramesObsevationMatches &match);

    private:
        size_t world_min_init_tracks_;
        const Intrinsics intrinsics_;
        NodeSequenceLocalizer &node_sequence_localizer_;
    };
}
