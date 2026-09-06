#include <fmt/format.h>
#include <glog/logging.h>
#include <limits>
#include <algorithm>

#include "algo/scene_graph/first_node_computer.h"

namespace algo
{
    std::optional<SceneNode> FirstNodeComputer::ComputeNode(const Intrinsics &intrinsics,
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

                auto node = SceneNode(next, std::move(initial_geometry->relative_pose));
                auto inliers = initial_geometry->inliers_img_features;
                std::optional<ImageFeatures> features = frame_features_repo_ == nullptr
                                                            ? std::nullopt
                                                            : frame_features_repo_->Get(next);

                for (auto i = size_t{0}; i < inliers.size(); ++i)
                {
                    FeatureIdx feature_idx = obs.feature_idx_2[inliers[i]];
                    Descriptor descriptor = features.has_value() ? features->DescriptorAt(feature_idx) : Descriptor();

                    auto track_id = track_repo_.RegisterTrack(initial_geometry->pts_3d.col(i), descriptor);
                    FeatureObservation feature_obs{
                        .frame_id = node.Id(),
                        .track_id = track_id,
                        .feature_idx = feature_idx,
                        .pt2d = obs.pts2d_2.col(inliers[i])};
                    node.AddObservation(feature_obs);
                }

                return node;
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