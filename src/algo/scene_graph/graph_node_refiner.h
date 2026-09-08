#pragma once

#include "algo/core.h"
#include "algo/odometry/refine_points.h"
#include "algo/scene_graph/scene_graph.h"
#include "algo/scene_graph/scene_node.h"
#include "algo/services/track_services.h"

namespace algo
{
    class GraphNodeRefiner
    {
    public:
        GraphNodeRefiner(const Intrinsics &intrinsics, TrackServices &track_services)
            : intrinsics_(intrinsics), track_services_(track_services) {}

        void RefineGraphNode(SceneGraph *graph, const SceneNode &node);

    private:
        const Intrinsics intrinsics_;
        TrackServices &track_services_;
    };
}
