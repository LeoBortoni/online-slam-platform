#pragma once

#include <optional>

#include "algo/core.h"
#include "algo/scene_graph/scene_graph.h"
#include "algo/odometry/geometry_initializer.h"

namespace algo
{
    class FirstNodeEstimator
    {
    public:
        FirstNodeEstimator(GeometryInitializer &geometry_initializer) : geometry_initializer_(geometry_initializer) {}

        std::optional<SceneNode> EstimateNode(const Intrinsics &intrinsics,
                                              const std::vector<FrameData> &frames_data,
                                              const std::vector<FrameMatch> &descriptor_matches);

    private:
        GeometryInitializer &geometry_initializer_;
    };

    std::optional<SceneNode> FirstNodeEstimator::EstimateNode(const Intrinsics &intrinsics,
                                                              const std::vector<FrameData> &frames_data,
                                                              const std::vector<FrameMatch> &frames_match)
    {
        int i = 0;
        do
        {
            FrameID curr = frames_data[i].id;
            FrameID next = frames_data[i + 1].id;
            FrameMatch match = frames_match[i];
            if (match.query_frame != curr || match.train_frame != next)
            {
                std::cout << fmt::format("FrameIds mismatch: {} and {}, match is {} and {}", curr, next, match.query_frame, match.train_frame) << std::endl;
            }

            auto initial_geometry = geometry_initializer_.EstimateRelativeGeometry(intrinsics, frames_data[i], frames_data[i + 1], frames_match[i]);
            if (initial_geometry.has_value())
            {
                        }

            i++;
        } while (i < frames_data.size());
    }
}