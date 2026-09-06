#pragma once

#include <optional>
#include <vector>

#include "algo/core.h"
#include "algo/odometry/geometry_initializer.h"
#include "algo/scene_graph/scene_node.h"
#include "algo/track/frame_features_repository.h"
#include "algo/track/track_repository.h"
#include "algo/frames_observation.h"

namespace algo
{
    class FirstNodeComputer
    {
    public:
        FirstNodeComputer(GeometryInitializer &geometry_initializer,
                          TrackRepository &track_repo,
                          const FrameFeaturesRepository *frame_features_repo,
                          size_t min_number_3dpts = 9)
            : geometry_initializer_(geometry_initializer),
              track_repo_(track_repo),
              frame_features_repo_(frame_features_repo),
              min_number_3dpts_(min_number_3dpts) {}

        std::optional<SceneNode> ComputeNode(const Intrinsics &intrinsics,
                                             const std::vector<FramesObsevationMatches> &frames_observation);

    private:
        GeometryInitializer &geometry_initializer_;
        TrackRepository &track_repo_;
        const FrameFeaturesRepository *frame_features_repo_;
        size_t min_number_3dpts_;
    };
}