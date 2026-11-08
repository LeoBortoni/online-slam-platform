#pragma once

#include "algo/core.h"
#include "algo/intrinsics.h"
#include "algo/odometry/refine_points.h"
#include "algo/scene_graph/world.h"

namespace algo
{
    class GraphNodeRefiner
    {
    public:
        explicit GraphNodeRefiner(const Intrinsics &intrinsics)
            : intrinsics_(intrinsics) {}

        void RefineGraphNode(World &world, FrameID node_id);

    private:
        const Intrinsics intrinsics_;
    };
}
