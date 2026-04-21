#pragma once

#include <optional>

#include <fmt/format.h>

#include "algo/core.h"
#include "algo/scene_graph/scene_graph.h"
#include "algo/scene_graph/scene_node.h"
#include "algo/odometry/geometry_initializer.h"

namespace algo
{
    class FirstNodeComputer
    {
    public:
        struct Result
        {
            SceneNode node;
            Eigen::Matrix3Xd pts3d;
            Eigen::Matrix2Xd pts2d;
            Descriptors descriptors;
        };

        FirstNodeComputer(GeometryInitializer &geometry_initializer) : geometry_initializer_(geometry_initializer) {}

        std::optional<Result> ComputeNode(const Intrinsics &intrinsics,
                                          const std::vector<FrameData> &frames_data,
                                          const std::vector<FrameMatch> &descriptor_matches);

    private:
        GeometryInitializer &geometry_initializer_;
    };
}