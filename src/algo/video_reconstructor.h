#pragma once

#include <expected>

#include "algo/core.h"
#include "algo/scene_graph/scene_graph.h"
#include "algo/odometry/geometry_initializer.h"

namespace algo
{
    class VideoReconstructor
    {
    public:
        enum class Error
        {
            kLostTrack,
            KImpossibleToInitialize,
            kInternal
        };

        VideoReconstructor(GeometryInitializer &geometry_initializer) : geometry_initializer_(geometry_initializer) {}

        std::expected<std::unique_ptr<SceneGraph>, VideoReconstructor::Error> Reconstruct(const Intrinsics &intrinsics,
                                                                                          const std::vector<FrameData> &frames_data,
                                                                                          const std::vector<FrameMatch> &frames_match);

    private:
        GeometryInitializer &geometry_initializer_;
    };
}