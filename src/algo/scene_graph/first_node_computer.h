#pragma once

#include <optional>
#include <vector>

#include "algo/core.h"
#include "algo/odometry/geometry_initializer.h"
#include "algo/scene_graph/scene_node.h"
#include "algo/services/feature_services.h"
#include "algo/services/track_services.h"
#include "algo/frames_observation.h"

namespace algo
{
    class FirstNodeComputer
    {
    public:
        FirstNodeComputer(GeometryInitializer &geometry_initializer,
                          TrackServices &track_services,
                          const FeatureServices &feature_services,
                          size_t min_number_3dpts = 9)
            : geometry_initializer_(geometry_initializer),
              track_services_(track_services),
              feature_services_(feature_services),
              min_number_3dpts_(min_number_3dpts) {}

        struct InitialNodes
        {
            SceneNode node1;
            SceneNode node2;
        };

        std::optional<InitialNodes> ComputeNodes(const Intrinsics &intrinsics,
                                                 const std::vector<FramesObsevationMatches> &frames_observation);

    private:
        GeometryInitializer &geometry_initializer_;
        TrackServices &track_services_;
        const FeatureServices &feature_services_;
        size_t min_number_3dpts_;
    };
}