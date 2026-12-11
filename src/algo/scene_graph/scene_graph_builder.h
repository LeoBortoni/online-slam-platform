#pragma once

#include "algo/core.h"
#include "algo/intrinsics.h"
#include "algo/frames_observation.h"
#include "algo/scene_graph/world.h"
#include "algo/scene_graph/first_node_computer.h"
#include "algo/scene_graph/graph_sequencer.h"

namespace algo
{
    class SceneGraphBuilder
    {
    public:
        SceneGraphBuilder(const Intrinsics &intrinsics,
                          GraphSequencer &graph_sequencer);

        bool Add(World &world, const FramesObsevationMatches &match);

    private:
        const Intrinsics intrinsics_;
        GraphSequencer &graph_sequencer_;
    };
}
