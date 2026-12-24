#pragma once

#include "algo/intrinsics.h"
#include "algo/scene_graph/world.h"
#include "algo/contracts/i_features_matcher.h"
#include "algo/scene_graph/graph_node_refiner.h"

namespace algo
{
    class Relocalizer
    {
    public:
        Relocalizer(const Intrinsics &intrinsics, IFeaturesMatcher &matcher, GraphNodeRefiner &node_refiner, size_t min_new_obs = 12);

        bool Relocalize(World &world, const FrameData &reference, const FrameData &frame_data);

    private:
        void Triangulate(World &world, const FrameData &reference, const FrameData &candidate) const;

        size_t min_new_obs_;
        const Intrinsics &intrinsics_;
        IFeaturesMatcher &matcher_;
        GraphNodeRefiner &node_refiner_;
    };
}
