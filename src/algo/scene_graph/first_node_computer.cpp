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

            std::cout << fmt::format("[FirstNodeComputer] Evaluating {} -> {}", curr, next) << std::endl;

            std::optional<GeometryInitializer::Result> initial_geometry = geometry_initializer_.EstimateRelativeGeometry(intrinsics, frames_data[i], frames_data[i + 1], frames_match[i]);

            if (initial_geometry.has_value())
            {
                auto num_pts = initial_geometry->pts_3d.cols();
                auto T = initial_geometry->relative_pose.T;

                auto min_depth = std::numeric_limits<double>::max();
                auto max_depth = std::numeric_limits<double>::lowest();
                auto sum_depth = 0.0;

                for (auto c = 0; c < num_pts; ++c)
                {
                    auto z = initial_geometry->pts_3d(2, c);
                    min_depth = std::min(min_depth, z);
                    max_depth = std::max(max_depth, z);
                    sum_depth += z;
                }

                auto mean_depth = num_pts > 0 ? sum_depth / num_pts : 0.0;

                std::cout << fmt::format("[FirstNodeComputer] Frames {} -> {} Init", curr, next) << std::endl;
                std::cout << fmt::format("[FirstNodeComputer] T_cw: [{:.4f}, {:.4f}, {:.4f}]", T.x(), T.y(), T.z()) << std::endl;
                std::cout << fmt::format("[FirstNodeComputer] Triangulated: {}", num_pts) << std::endl;
                std::cout << fmt::format("[FirstNodeComputer] Z Stats - Min: {:.2f}, Max: {:.2f}, Mean: {:.2f}", min_depth, max_depth, mean_depth) << std::endl;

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