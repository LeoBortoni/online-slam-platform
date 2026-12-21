#pragma once

#include "algo/core.h"
#include "algo/intrinsics.h"
#include "algo/frames_observation.h"
#include "algo/scene_graph/world.h"
#include "algo/scene_graph/graph_node_refiner.h"

namespace algo
{
    class NodeSequenceLocalizer
    {
    public:
        NodeSequenceLocalizer(const Intrinsics &intrinsics,
                              GraphNodeRefiner &graph_node_refiner,
                              bool local_refinement_enabled)
            : intrinsics_(intrinsics),
              graph_node_refiner_(graph_node_refiner),
              local_refinement_enabled_(local_refinement_enabled) {}

        bool LocalizeSequence(World &world, const FramesObsevationMatches &obs);

    private:
        const Intrinsics intrinsics_;
        GraphNodeRefiner &graph_node_refiner_;
        bool local_refinement_enabled_;
    };
}
