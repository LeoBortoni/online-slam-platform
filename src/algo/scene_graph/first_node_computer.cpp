#include <fmt/format.h>
#include <iostream>
#include <limits>
#include <algorithm>

#include <algo/scene_graph/first_node_computer.h>

namespace algo
{
    std::optional<FirstNodeComputer::Result> FirstNodeComputer::ComputeNode(const Intrinsics &intrinsics,
                                                                            const std::vector<FrameData> &frames_data,
                                                                            const std::vector<FrameMatch> &frames_match)
    {
        size_t i = 0;
        do
        {
            FrameID curr = frames_data[i].id;
            FrameID next = frames_data[i + 1].id;
            FrameMatch match = frames_match[i];

            if (match.query_frame != curr || match.train_frame != next)
            {
                std::cout << fmt::format("[FirstNodeComputer] FrameIds mismatch: {} and {}, match is {} and {}", curr, next, match.query_frame, match.train_frame) << std::endl;
            }

            std::cout << fmt::format("[FirstNodeComputer] Evaluating {} -> {}, with {} matches", curr, next, match.features_match.size()) << std::endl;

            std::optional<GeometryInitializer::Result> initial_geometry = geometry_initializer_.EstimateRelativeGeometry(intrinsics, frames_data[i], frames_data[i + 1], frames_match[i]);
            size_t min_3d_pts_number = 80;
            if (initial_geometry.has_value() && initial_geometry->pts_3d.cols() >= min_3d_pts_number)
            {
                std::cout << fmt::format("[FirstNodeComputer] First node with 3D pts: {}", initial_geometry->pts_3d.cols()) << std::endl;
                return FirstNodeComputer::Result{
                    .node = SceneNode(next, std::move(initial_geometry->relative_pose)),
                    .pts3d = std::move(initial_geometry->pts_3d),
                    .inliers_img_features = std::move(initial_geometry->inliers_img_features)};
            }

            i++;
        } while (i < frames_data.size());

        return std::nullopt;
    }
}