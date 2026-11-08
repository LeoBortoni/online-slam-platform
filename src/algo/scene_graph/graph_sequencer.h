#pragma once

#include "algo/core.h"
#include "algo/intrinsics.h"
#include "algo/scene_graph/world.h"
#include "algo/scene_graph/node_sequence_computer.h"
#include "algo/scene_graph/graph_node_refiner.h"

namespace algo
{
    class GraphSequencer
    {
    public:
        GraphSequencer(const Intrinsics &intrinsics,
                       NodeSequenceComputer &node_sequence_computer,
                       GraphNodeRefiner &graph_node_refiner,
                       bool local_refinement_enabled)
            : intrinsics_(intrinsics),
              node_sequence_computer_(node_sequence_computer),
              graph_node_refiner_(graph_node_refiner),
              local_refinement_enabled_(local_refinement_enabled) {}

        bool Extend(World &world, const FramesObsevationMatches &obs);

    private:
        const Intrinsics intrinsics_;
        NodeSequenceComputer &node_sequence_computer_;
        GraphNodeRefiner &graph_node_refiner_;
        bool local_refinement_enabled_;
    };
}
