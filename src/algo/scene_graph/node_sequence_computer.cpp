#include <fmt/format.h>
#include <algorithm>
#include <cassert>
#include <iostream>
#include <utility>

#include "algo/scene_graph/scene_node.h"
#include "algo/scene_graph/node_sequence_computer.h"
#include "algo/points_from_matches.h"

namespace algo
{
    namespace
    {
        struct KnownMatches
        {
            Eigen::Matrix3Xd pts3d;
            Eigen::Matrix2Xd pts2d;
            std::vector<TrackID> track_ids;
            std::vector<FeatureIdx> train_indices;
        };

        struct UnknownMatches
        {
            std::vector<FeatureMatch> matches;
        };

        std::pair<KnownMatches, UnknownMatches> ParseMatches(const SceneNode &node,
                                                             const std::vector<FeatureMatch> &matches,
                                                             const std::vector<Track> &tracks,
                                                             const ImageFeatures &img_features2)
        {
            const size_t max_possible_matches = matches.size();

            Eigen::Matrix3Xd known_pts3d(3, max_possible_matches);
            Eigen::Matrix2Xd known_pts2d(2, max_possible_matches);

            std::vector<TrackID> known_track_ids;
            std::vector<FeatureIdx> known_train_indices;
            std::vector<FeatureMatch> unknown_matches;

            known_track_ids.reserve(max_possible_matches);
            known_train_indices.reserve(max_possible_matches);
            unknown_matches.reserve(max_possible_matches);

            size_t known_count = 0;

            for (const FeatureMatch &m : matches)
            {
                auto it = std::ranges::find(node.GetObservations(), m.feature_query_idx, &FeatureObservation::frame_feature_idx);

                if (it != node.GetObservations().end())
                {
                    size_t track_idx = static_cast<size_t>(std::distance(node.GetObservations().begin(), it));
                    const Track &track = tracks[track_idx];

                    known_track_ids.push_back(track.id);
                    known_pts3d.col(known_count) = track.pt3d;

                    FeatureIdx train_idx = static_cast<FeatureIdx>(m.feature_train_idx);
                    known_train_indices.push_back(train_idx);

                    known_pts2d(0, known_count) = img_features2.feature_pts[train_idx].x;
                    known_pts2d(1, known_count) = img_features2.feature_pts[train_idx].y;

                    known_count++;
                }
                else
                {
                    unknown_matches.push_back(m);
                }
            }

            known_pts3d.conservativeResize(3, known_count);
            known_pts2d.conservativeResize(2, known_count);

            KnownMatches known{std::move(known_pts3d), std::move(known_pts2d), std::move(known_track_ids), std::move(known_train_indices)};
            UnknownMatches unknown{std::move(unknown_matches)};

            return std::make_pair(std::move(known), std::move(unknown));
        }

        std::vector<FeatureObservation> BuildObservations(FrameID frame_id,
                                                          const std::vector<size_t> &inliers,
                                                          const std::vector<FeatureIdx> &train_indices,
                                                          const std::vector<TrackID> &track_ids,
                                                          const ImageFeatures &img_features)
        {
            std::vector<FeatureObservation> observations;
            observations.reserve(inliers.size());

            for (size_t inlier_idx : inliers)
            {
                FeatureIdx train_idx = train_indices[inlier_idx];

                FeatureObservation obs;
                obs.frame_id = frame_id;
                obs.track_id = track_ids[inlier_idx];
                obs.frame_feature_idx = train_idx;
                obs.pt2d = Eigen::Vector2d(img_features.feature_pts[train_idx].x,
                                           img_features.feature_pts[train_idx].y);

                observations.push_back(obs);
            }

            return observations;
        }
    }

    NodeSequenceComputer::NodeSequenceComputer(const Intrinsics &intrinsics,
                                               PnPSolver &pnp_solver,
                                               Triangulator &triangulator,
                                               ConsistenceTriangulationFilter &triangulation_filter)
        : intrinsics_(intrinsics),
          pnp_solver_(pnp_solver),
          triangulator_(triangulator),
          triangulation_filter_(triangulation_filter)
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
        const ImageFeatures &img_features1,
        const ImageFeatures &img_features2,
        const std::vector<FeatureMatch> &unknown_matches) const
    {
        if (unknown_matches.empty())
        {
            return TriangulationResult{std::vector<FeatureIdx>(), Eigen::Matrix3Xd(3, 0)};
        }

        MatchedCoordinates unknown_pts = Points2DFromMatches(img_features1.feature_pts, img_features2.feature_pts, unknown_matches);

        std::optional<Eigen::Matrix3Xd> novel_pts3d = triangulator_.GetPts3D(
            intrinsics_, pose_node1, pose_node2, unknown_pts.query_pts, unknown_pts.train_pts);

        if (!novel_pts3d)
        {
            return TriangulationResult{std::vector<FeatureIdx>(), Eigen::Matrix3Xd(3, 0)};
        }

        std::vector<size_t> triangulation_inliers = triangulation_filter_.GetFilter(
            intrinsics_, pose_node1, pose_node2, unknown_pts.query_pts, unknown_pts.train_pts, novel_pts3d.value());

        std::vector<FeatureIdx> novel_features_2_idxs;
        novel_features_2_idxs.reserve(triangulation_inliers.size());
        for (size_t local_idx : triangulation_inliers)
        {
            novel_features_2_idxs.push_back(
                static_cast<FeatureIdx>(unknown_matches[local_idx].feature_train_idx));
        }

        return TriangulationResult{
            std::move(novel_features_2_idxs),
            novel_pts3d.value()(Eigen::all, triangulation_inliers)};
    }

    std::optional<NodeSequenceComputer::Result> NodeSequenceComputer::Next(
        const SceneNode &node1,
        const ImageFeatures &img_features1,
        const ImageFeatures &img_features2,
        const FrameMatch &match,
        const std::vector<Track> &node_1_tracks) const
    {
        std::cout << fmt::format("[NodeSequenceComputer] Input Node1 Tracks: {}", node_1_tracks.size()) << std::endl;
        std::cout << fmt::format("[NodeSequenceComputer] Input Match Feature Count: {}", match.features_match.size()) << std::endl;
        const auto &[known_matches_data, unknown_matches] = ParseMatches(node1, match.features_match, node_1_tracks, img_features2);

        std::cout << fmt::format("[NodeSequenceComputer] 3D-2D pairs passed to PnP: {}", known_matches_data.track_ids.size()) << std::endl;

        std::optional<CameraPoseResult> pose_result = ComputeCameraPose(
            known_matches_data.pts2d,
            known_matches_data.pts3d);

        if (!pose_result)
        {
            return std::nullopt;
        }

        std::cout << fmt::format("[NodeSequenceComputer] PnP Inliers returned by RANSAC: {}", pose_result->inliers.size()) << std::endl;

        std::vector<FeatureObservation> obs = BuildObservations(
            match.train_frame, pose_result->inliers, known_matches_data.train_indices, known_matches_data.track_ids, img_features2);

        SceneNode node2(match.train_frame, pose_result->pose);
        node2.AddObservations(obs);

        const auto &[features_2_idxs, novel_pts3d] = TriangulateNovelFeatures(
            node1.camera_pose, node2.camera_pose, img_features1, img_features2, unknown_matches.matches);

        return Result{
            std::move(node2),
            std::move(features_2_idxs),
            std::move(novel_pts3d)};
    }
}