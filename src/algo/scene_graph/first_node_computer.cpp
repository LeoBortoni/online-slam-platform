#include <fmt/format.h>
#include <iostream>
#include <limits>
#include <algorithm>

#include "algo/scene_graph/first_node_computer.h"

namespace algo
{
    std::optional<SceneNode> FirstNodeComputer::ComputeNode(const Intrinsics &intrinsics,
                                                            const std::vector<FramesObsevation> &frames_observation)
    {
        for (const auto &obs : frames_observation)
        {
            auto curr = obs.frame1_id;
            auto next = obs.frame2_id;

            std::cout << fmt::format("[FirstNodeComputer] Evaluating {} -> {}, with {} matches", curr, next, obs.pts2d_1.cols()) << std::endl;

            auto initial_geometry = geometry_initializer_.EstimateRelativeGeometry(intrinsics, obs);

            if (initial_geometry.has_value() && initial_geometry->pts_3d.cols() >= min_number_3dpts_)
            {
                std::cout << fmt::format("[FirstNodeComputer] First node with 3D pts: {}", initial_geometry->pts_3d.cols()) << std::endl;

                auto node = SceneNode(next, std::move(initial_geometry->relative_pose));
                auto inliers = initial_geometry->inliers_img_features;
                auto inlier_descriptors = Descriptors(obs.d2.rows(), inliers.size());

                for (auto i = size_t{0}; i < inliers.size(); ++i)
                {
                    inlier_descriptors.col(i) = obs.d2.col(inliers[i]);
                    auto track_id = track_repo_.RegisterTrack(initial_geometry->pts_3d.col(i), inlier_descriptors.col(i));
                    FeatureObservation feature_obs{
                        .frame_id = node.Id(),
                        .track_id = track_id,
                        .pt2d = obs.pts2d_2.col(inliers[i])};
                    node.AddObservation(feature_obs);
                }

                return node;
            }
            else if (!initial_geometry.has_value())
            {
                std::cout << fmt::format("[FirstNodeComputer] Evaluating {} -> {} failed with no result", curr, next) << std::endl;
            }
            else
            {
                std::cout << fmt::format("[FirstNodeComputer] Evaluating {} -> {} failed with no min amount of pts: {}", curr, next, initial_geometry->pts_3d.cols()) << std::endl;
            }
        }

        return std::nullopt;
    }
}