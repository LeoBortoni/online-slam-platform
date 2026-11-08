#include <fmt/format.h>
#include <glog/logging.h>
#include <limits>
#include <algorithm>

#include "algo/odometry/two_view_reconstruction.h"
#include "algo/scene_graph/first_node_computer.h"

namespace algo
{
    std::optional<FirstNodeComputer::InitialNodes> FirstNodeComputer::ComputeNodes(const Intrinsics &intrinsics,
                                                                                   const FramesObsevationMatches &obs)
    {
        auto curr = obs.frame1_id;
        auto next = obs.frame2_id;

        LOG(INFO) << fmt::format("Evaluating {} -> {}, with {} matches", curr, next, obs.pts2d_1.cols());

        auto initial_geometry = ReconstructTwoViews(intrinsics, obs.pts2d_1, obs.pts2d_2);

        if (!initial_geometry.has_value())
        {
            LOG(INFO) << fmt::format("Evaluating {} -> {} failed with no result", curr, next);
            return std::nullopt;
        }

        if (initial_geometry->pts3d.cols() < min_number_3dpts_)
        {
            LOG(INFO) << fmt::format("Evaluating {} -> {} failed with no min amount of pts: {}", curr, next, initial_geometry->pts3d.cols());
            return std::nullopt;
        }

        LOG(INFO) << fmt::format("First node with 3D pts: {}", initial_geometry->pts3d.cols());

        CameraPose origin(Eigen::Vector3d::Zero(), Eigen::Matrix3d::Identity());
        Node node1{.id = curr, .pose = origin, .observations = {}};
        Node node2{.id = next, .pose = std::move(initial_geometry->relative_pose), .observations = {}};

        const std::vector<size_t> &match_idxs = initial_geometry->inlier_matches;
        std::vector<NovelTrack> tracks;
        tracks.reserve(match_idxs.size());

        for (auto i = size_t{0}; i < match_idxs.size(); ++i)
        {
            FeatureCorrespondence match = obs.MatchAt(match_idxs[i]);
            tracks.push_back(NovelTrack{
                .pt3d = initial_geometry->pts3d.col(i),
                .observations = {Observation{.id = match.frame1_id, .pt2d = match.pt2d_1, .descriptor = match.descriptor_1},
                                 Observation{.id = match.frame2_id, .pt2d = match.pt2d_2, .descriptor = match.descriptor_2}}});
        }

        return InitialNodes{std::move(node1), std::move(node2), std::move(tracks)};
    }
}
