#include <fmt/format.h>
#include <algorithm>
#include <cassert>
#include <iostream>
#include <utility>

#include <algo/scene_graph/node_computer.h>
#include <algo/scene_graph/scene_node.h>
#include <algo/points_from_matches.h>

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
                std::vector<FeatureObservation>::const_iterator it = std::ranges::find(node.observations, m.feature_query_idx, &FeatureObservation::frame_feature_idx);

                if (it != node.observations.end())
                {
                    size_t track_idx = static_cast<size_t>(std::distance(node.observations.begin(), it));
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

            std::optional<GeometryInitializer::Result> initial_geometry = geometry_initializer_.EstimateRelativeGeometry(intrinsics, frames_data[i], frames_data[i + 1], frames_match[i]);

            if (initial_geometry.has_value())
            {
                return FirstNodeComputer::Result{
                    .node = SceneNode(next, std::move(initial_geometry->relative_pose)),
                    .pts3d = std::move(initial_geometry->pts_3d),
                    .inliers_img_features = std::move(initial_geometry->inliers_img_features)};
            }

            i++;
        } while (i < frames_data.size());

        return std::nullopt;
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

    NodeSequenceComputer::TriangulationResult NodeSequenceComputer::TriangulateNewFeatures(
        const SceneNode &node1,
        const SceneNode &new_node,
        const ImageFeatures &img_features1,
        const ImageFeatures &img_features2,
        const std::vector<FeatureMatch> &unknown_matches) const
    {
        if (unknown_matches.empty())
        {
            return TriangulationResult{std::vector<FeatureIdx>(), Eigen::Matrix3Xd(3, 0)};
        }

        MatchedCoordinates tri_pts = Points2DFromMatches(img_features1.feature_pts, img_features2.feature_pts, unknown_matches);

        std::vector<FeatureIdx> unknown_train_indices;
        unknown_train_indices.reserve(unknown_matches.size());

        for (const FeatureMatch &match : unknown_matches)
        {
            unknown_train_indices.push_back(static_cast<FeatureIdx>(match.feature_train_idx));
        }

        std::optional<Eigen::Matrix3Xd> pts3d_res = triangulator_.GetPts3D(
            intrinsics_, node1.camera_pose, new_node.camera_pose, tri_pts.query_pts, tri_pts.train_pts);

        if (!pts3d_res)
        {
            return TriangulationResult{std::vector<FeatureIdx>(), Eigen::Matrix3Xd(3, 0)};
        }

        std::vector<size_t> tri_inliers = triangulation_filter_.GetFilter(
            intrinsics_, node1.camera_pose, new_node.camera_pose, tri_pts.query_pts, tri_pts.train_pts, pts3d_res.value());

        std::vector<FeatureIdx> final_new_train_indices;
        final_new_train_indices.reserve(tri_inliers.size());

        for (size_t local_idx : tri_inliers)
        {
            final_new_train_indices.push_back(unknown_train_indices[local_idx]);
        }

        return TriangulationResult{
            std::move(final_new_train_indices),
            pts3d_res.value()(Eigen::all, tri_inliers)};
    }

    std::optional<NodeSequenceComputer::Result> NodeSequenceComputer::Next(
        const SceneNode &node1,
        const ImageFeatures &img_features1,
        const ImageFeatures &img_features2,
        const FrameMatch &match,
        const std::vector<Track> &node_1_tracks) const
    {
        const auto &[known_matches_data, unknown_matches] = ParseMatches(node1, match.features_match, node_1_tracks, img_features2);

        std::optional<CameraPoseResult> pose_result = ComputeCameraPose(
            known_matches_data.pts2d,
            known_matches_data.pts3d);

        if (!pose_result)
        {
            return std::nullopt;
        }

        SceneNode new_node(match.train_frame, pose_result->pose);

        std::vector<FeatureObservation> obs = BuildObservations(
            new_node.Id(), pose_result->inliers, known_matches_data.train_indices, known_matches_data.track_ids, img_features2);

        const auto &[features_2_idxs, new_pts3d] = TriangulateNewFeatures(
            node1, new_node, img_features1, img_features2, unknown_matches.matches);

        return Result{
            std::move(new_node),
            std::move(obs),
            std::move(features_2_idxs),
            std::move(new_pts3d)};
    }
}