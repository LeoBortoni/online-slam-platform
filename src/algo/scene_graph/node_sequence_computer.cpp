#include "algo/scene_graph/node_sequence_computer.h"

#include <fmt/format.h>
#include <algorithm>
#include <cassert>
#include <glog/logging.h>
#include <utility>

#include "algo/scene_graph/scene_node.h"

namespace algo
{
    namespace
    {
        struct Matches
        {
            std::vector<size_t> known_match_idxs;
            std::vector<TrackID> known_track_id;
            std::vector<size_t> unknown_match_idxs;
        };

        Matches ParseMatches(const SceneNode &node,
                             const FramesObsevationMatches &obs)
        {
            const size_t max_possible_matches = obs.pts2d_1.cols();
            Matches parsed_matches;
            parsed_matches.unknown_match_idxs.reserve(max_possible_matches);
            parsed_matches.known_match_idxs.reserve(max_possible_matches);
            parsed_matches.known_track_id.reserve(max_possible_matches);

            const std::vector<FeatureObservation> &node_observations = node.GetObservations();

            for (size_t i = 0; i < max_possible_matches; ++i)
            {
                Eigen::Vector2d pt1 = obs.pts2d_1.col(i);
                auto it = std::ranges::find_if(node_observations, [&](const FeatureObservation &o)
                                               { return (o.pt2d - pt1).norm() < 1e-6; });

                if (it != node_observations.end())
                {
                    parsed_matches.known_match_idxs.push_back(i);
                    parsed_matches.known_track_id.push_back(it->track_id);
                }
                else
                {
                    parsed_matches.unknown_match_idxs.push_back(i);
                }
            }

            return parsed_matches;
        }

        std::vector<size_t> ResolveNovelMatchIdxs(const std::vector<size_t> &inlier_indices,
                                                   const std::vector<size_t> &unknown_match_idxs)
        {
            std::vector<size_t> match_idxs;
            match_idxs.reserve(inlier_indices.size());

            for (size_t local_idx : inlier_indices)
            {
                match_idxs.push_back(unknown_match_idxs[local_idx]);
            }

            return match_idxs;
        }

        struct NovelObservation
        {
            FeatureObservation node1_obs;
            FeatureObservation node2_obs;
        };

        NovelObservation RegisterNovelTrack(const FramesObsevationMatches &obs,
                                            size_t match_idx,
                                            const Eigen::Vector3d &pt3d,
                                            const std::optional<ImageFeatures> &features,
                                            TrackRepository &track_repo)
        {
            FeatureIdx feature_idx_1 = obs.feature_idx_1[match_idx];
            FeatureIdx feature_idx_2 = obs.feature_idx_2[match_idx];

            Descriptor descriptor = features.has_value() ? features->DescriptorAt(feature_idx_2) : Descriptor();
            TrackID track_id = track_repo.RegisterTrack(pt3d, descriptor);

            NovelObservation novel_obs;

            novel_obs.node1_obs.frame_id = obs.frame1_id;
            novel_obs.node1_obs.track_id = track_id;
            novel_obs.node1_obs.feature_idx = feature_idx_1;
            novel_obs.node1_obs.pt2d = obs.pts2d_1.col(match_idx);

            novel_obs.node2_obs.frame_id = obs.frame2_id;
            novel_obs.node2_obs.track_id = track_id;
            novel_obs.node2_obs.feature_idx = feature_idx_2;
            novel_obs.node2_obs.pt2d = obs.pts2d_2.col(match_idx);

            return novel_obs;
        }
    }

    NodeSequenceComputer::NodeSequenceComputer(const Intrinsics &intrinsics,
                                               PnPSolver &pnp_solver,
                                               Triangulator &triangulator,
                                               ConsistenceTriangulationFilter &triangulation_filter,
                                               TrackRepository &track_repo,
                                               const FrameFeaturesRepository *frame_features_repo)
        : intrinsics_(intrinsics),
          pnp_solver_(pnp_solver),
          triangulator_(triangulator),
          triangulation_filter_(triangulation_filter),
          track_repo_(track_repo),
          frame_features_repo_(frame_features_repo)
    {
    }

    std::optional<NodeSequenceComputer::CameraPoseResult> NodeSequenceComputer::ComputeCameraPose(
        const Eigen::Matrix2Xd &known_pts2d,
        const Eigen::Matrix3Xd &known_pts3d) const
    {
        if (known_pts3d.cols() < 6)
        {
            return std::nullopt;
        }

        std::optional<PnPSolver::Result> pnp_result = pnp_solver_.Solve(intrinsics_, known_pts2d, known_pts3d);

        if (!pnp_result)
        {
            return std::nullopt;
        }

        CameraPose new_pose{pnp_result->R, pnp_result->T};

        return CameraPoseResult{std::move(new_pose), std::move(pnp_result->inliers)};
    }

    NodeSequenceComputer::TriangulationResult NodeSequenceComputer::TriangulateNovelFeatures(
        const CameraPose &pose_node1,
        const CameraPose &pose_node2,
        const Eigen::Matrix2Xd &unknown_pts1,
        const Eigen::Matrix2Xd &unknown_pts2) const
    {
        if (unknown_pts1.cols() == 0)
        {
            return TriangulationResult{std::vector<size_t>(), Eigen::Matrix3Xd(3, 0)};
        }

        std::optional<Eigen::Matrix3Xd> novel_pts3d = triangulator_.GetPts3D(
            intrinsics_, pose_node1, pose_node2, unknown_pts1, unknown_pts2);

        if (!novel_pts3d)
        {
            return TriangulationResult{std::vector<size_t>(), Eigen::Matrix3Xd(3, 0)};
        }

        std::vector<size_t> triangulation_inliers = triangulation_filter_.GetFilter(
            intrinsics_, pose_node1, pose_node2, unknown_pts1, unknown_pts2, novel_pts3d.value());

        Eigen::Matrix3Xd filtered_novel_pts = novel_pts3d.value()(Eigen::all, triangulation_inliers);

        return TriangulationResult{
            std::move(triangulation_inliers),
            std::move(filtered_novel_pts)};
    }

    std::optional<NodeSequenceComputer::NextResult> NodeSequenceComputer::Next(
        const SceneNode &node1,
        const FramesObsevationMatches &obs)
    {
        LOG(INFO) << fmt::format("Input Match Feature Count: {}", obs.pts2d_1.cols());

        const Matches parsed_matches = ParseMatches(node1, obs);

        Eigen::Matrix2Xd known_pts2d_1 = obs.pts2d_1(Eigen::all, parsed_matches.known_match_idxs);
        Eigen::Matrix2Xd known_pts2d_2 = obs.pts2d_2(Eigen::all, parsed_matches.known_match_idxs);
        Eigen::Matrix3Xd known_pts3d(3, parsed_matches.known_track_id.size());

        for (size_t i = 0; i < parsed_matches.known_track_id.size(); ++i)
        {
            TrackID id = parsed_matches.known_track_id[i];
            known_pts3d.col(i) = track_repo_.GetTrack(id).pt3d;
        }

        LOG(INFO) << fmt::format("3D-2D pairs passed to PnP: {}", parsed_matches.known_match_idxs.size());

        std::optional<CameraPoseResult> pose_result = ComputeCameraPose(
            known_pts2d_2,
            known_pts3d);

        if (!pose_result)
        {
            return std::nullopt;
        }

        LOG(INFO) << fmt::format("PnP Inliers result: {}", pose_result->inliers.size());

        SceneNode node2(obs.frame2_id, pose_result->pose);

        for (size_t inlier_idx : pose_result->inliers)
        {
            FeatureObservation f_obs;
            f_obs.frame_id = obs.frame2_id;
            f_obs.track_id = parsed_matches.known_track_id[inlier_idx];
            f_obs.feature_idx = obs.feature_idx_2[parsed_matches.known_match_idxs[inlier_idx]];
            f_obs.pt2d = known_pts2d_2.col(inlier_idx);
            node2.AddObservation(f_obs);
        }

        Eigen::Matrix2Xd unknown_pts1 = obs.pts2d_1(Eigen::all, parsed_matches.unknown_match_idxs);
        Eigen::Matrix2Xd unknown_pts2 = obs.pts2d_2(Eigen::all, parsed_matches.unknown_match_idxs);

        const TriangulationResult triangulation_result = TriangulateNovelFeatures(
            node1.camera_pose, node2.camera_pose, unknown_pts1, unknown_pts2);

        const Eigen::Matrix3Xd &novel_pts3d = triangulation_result.novel_pts3d;
        LOG(INFO) << fmt::format("Triangulated Novel pts: {}", novel_pts3d.cols());

        std::vector<FeatureObservation> node1_new_observations;

        if (novel_pts3d.cols() > 0)
        {
            std::vector<size_t> novel_match_idxs = ResolveNovelMatchIdxs(
                triangulation_result.inlier_indices, parsed_matches.unknown_match_idxs);

            std::optional<ImageFeatures> features = frame_features_repo_ == nullptr
                                                        ? std::nullopt
                                                        : frame_features_repo_->Get(obs.frame2_id);

            node1_new_observations.reserve(novel_match_idxs.size());

            for (size_t i = 0; i < novel_match_idxs.size(); ++i)
            {
                NovelObservation novel_obs = RegisterNovelTrack(
                    obs, novel_match_idxs[i], novel_pts3d.col(i), features, track_repo_);

                node2.AddObservation(novel_obs.node2_obs);
                node1_new_observations.push_back(novel_obs.node1_obs);
            }
        }

        return NextResult{std::move(node2), std::move(node1_new_observations)};
    }
}