#include <fmt/format.h>
#include <glog/logging.h>
#include <limits>
#include <algorithm>

#include "algo/scene_graph/first_node_computer.h"

namespace algo
{
    std::optional<FirstNodeComputer::InitialNodes> FirstNodeComputer::ComputeNodes(const Intrinsics &intrinsics,
                                                                                   const std::vector<FramesObsevationMatches> &frames_observation)
    {
        for (const auto &obs : frames_observation)
        {
            auto curr = obs.frame1_id;
            auto next = obs.frame2_id;

            LOG(INFO) << fmt::format("Evaluating {} -> {}, with {} matches", curr, next, obs.pts2d_1.cols());

            auto initial_geometry = geometry_initializer_.EstimateRelativeGeometry(intrinsics, obs);

            if (initial_geometry.has_value() && initial_geometry->pts_3d.cols() >= min_number_3dpts_)
            {
                LOG(INFO) << fmt::format("First node with 3D pts: {}", initial_geometry->pts_3d.cols());

                CameraPose origin{.R = Eigen::Matrix3d::Identity(), .T = Eigen::Vector3d::Zero()};
                SceneNode node1(curr, origin);
                SceneNode node2(next, std::move(initial_geometry->relative_pose));

                const std::vector<size_t> &match_idxs = initial_geometry->inliers_img_features;
                FrameDescriptors frame2_descriptors = feature_services_.DescriptorsOf(next);

                for (auto i = size_t{0}; i < match_idxs.size(); ++i)
                {
                    FeatureCorrespondence match = obs.MatchAt(match_idxs[i]);
                    TrackServices::Observations novel_obs = track_services_.RegisterCorrespondence(
                        match, initial_geometry->pts_3d.col(i), frame2_descriptors.At(match.feature_idx_2));

                    node1.AddObservation(novel_obs.node1_obs);
                    node2.AddObservation(novel_obs.node2_obs);
                }

                return InitialNodes{std::move(node1), std::move(node2)};
            }
            else if (!initial_geometry.has_value())
            {
                LOG(INFO) << fmt::format("Evaluating {} -> {} failed with no result", curr, next);
            }
            else
            {
                LOG(INFO) << fmt::format("Evaluating {} -> {} failed with no min amount of pts: {}", curr, next, initial_geometry->pts_3d.cols());
            }
        }

        return std::nullopt;
    }
}