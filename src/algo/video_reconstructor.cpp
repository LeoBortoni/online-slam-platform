#include "algo/video_reconstructor.h"

#include <expected>
#include <iostream>
#include <ranges>
#include <algorithm>

#include <fmt/format.h>

#include "algo/atlas.h"
#include "algo/scene_graph/scene_graph.h"
#include "algo/metrics/reproj_error.h"

namespace algo
{
    namespace
    {
        std::pair<Eigen::Matrix2Xd, Descriptors> FetchImageFeatures(FrameID target_id,
                                                                    const std::vector<FrameData> &frames_data,
                                                                    const std::vector<size_t> &inliers_img_features)
        {
            auto it = std::find_if(frames_data.begin(), frames_data.end(),
                                   [target_id](const FrameData &fd)
                                   { return fd.id == target_id; });

            if (it == frames_data.end())
            {
                throw std::runtime_error("[FetchImageFeatures] Target FrameID not found.");
            }

            const auto &features = it->frame_features;
            const size_t num_inliers = inliers_img_features.size();

            Eigen::Matrix2Xd pts2d(2, num_inliers);
            Descriptors descriptors(features.descriptors.rows(), num_inliers);

            for (size_t i = 0; i < num_inliers; ++i)
            {
                const size_t idx = inliers_img_features[i];

                pts2d(0, i) = features.feature_pts[idx].x;
                pts2d(1, i) = features.feature_pts[idx].y;
                descriptors.col(i) = features.descriptors.col(idx);
            }

            return {pts2d, descriptors};
        }

        std::vector<TrackID> RegisterTracks(const Eigen::Matrix3Xd &pts3d, const Descriptors &descriptors, SceneGraph *graph_ptr)
        {
            std::vector<TrackID> ids;
            ids.reserve(pts3d.cols());
            for (size_t i = 0; i < pts3d.cols(); i++)
            {
                TrackID id = graph_ptr->RegisterTrack(pts3d.col(i), descriptors.col(i).transpose());
                ids.push_back(id);
            }
            return ids;
        }

        void InsertNodeAndGeometry(const SceneNode &node,
                                   const Eigen::Matrix2Xd &pts2d,
                                   const Eigen::Matrix3Xd &pts3d,
                                   const Descriptors &descriptors,
                                   const std::vector<size_t> &features_idx,
                                   SceneGraph *graph_ptr)
        {
            assert(pts2d.cols() == pts3d.cols() && pts2d.cols() == descriptors.cols() && pts2d.cols() == features_idx.size());
            graph_ptr->AddNode(node);
            std::vector<TrackID> track_ids = RegisterTracks(pts3d, descriptors, graph_ptr);
            for (size_t i = 0; i < track_ids.size(); i++)
            {
                FeatureObservation obs;
                obs.track_id = track_ids[i];
                obs.pt2d = pts2d.col(i);
                obs.frame_id = node.Id();
                obs.frame_feature_idx = features_idx[i];
                graph_ptr->LinkObservationToNode(node.Id(), obs);
            }
        }

        void LogNodeReprojectionError(const Intrinsics &intrinsics, SceneGraph *graph, FrameID frame_id)
        {
            const SceneNode &node = graph->GetNode(frame_id);
            size_t num_obs = node.observations.size();

            if (num_obs == 0)
            {
                std::cout << std::format("Node {} has 0 observations.", frame_id) << std::endl;
                return;
            }

            Eigen::Matrix<double, 3, 4> extrinsics;
            extrinsics.block<3, 3>(0, 0) = node.camera_pose.R;
            extrinsics.col(3) = node.camera_pose.T;
            Eigen::Matrix<double, 3, 4> P = intrinsics.K * extrinsics;

            Eigen::Matrix2Xd pts_2d(2, num_obs);
            Eigen::Matrix3Xd pts_3d(3, num_obs);

            for (size_t i = 0; i < num_obs; ++i)
            {
                const FeatureObservation &obs = node.observations[i];
                const Track &track = graph->GetTrack(obs.track_id);

                pts_2d.col(i) = obs.pt2d;
                pts_3d.col(i) = track.pt3d;
            }

            std::optional<ReprojErrorResult> result = ReprojectionError(pts_2d, pts_3d, P);
            LogSuspiciousPoints(pts_2d, pts_3d, P);

            if (result.has_value())
            {
                std::cout << std::format("Node {} Reprojection Error: mean = {:.2f}, std = {:.2f}", frame_id, result->mean, result->std) << std::endl;
                return;
            }
            std::cout << std::format("Failed to compute reprojection error for Node {}.", frame_id) << std::endl;
        }
    }

    // struct SequenceResult
    // {
    //     SceneNode node;
    //     std::vector<TrackID> intersection_tracks; // Adds as observation to new node
    //     std::vector<size_t> inliners;
    //     Eigen::Matrix3Xd pts3d;
    //     Eigen::Matrix2Xd pts2d;
    // };

    // class NodeSequenceComputer
    // {
    // public:
    //     NodeSequenceComputer(const Intrinsics &intrinsics,
    //                          const PnPSolver &pnp_solver,
    //                          const Triangulator &triangulator,
    //                          const ConsistenceTriangulationFilter &triangulation_filter);

    //     std::optional<SequenceResult> Next(const SceneNode &node1,
    //                                        const ImageFeatures &img_features1,
    //                                        const ImageFeatures &img_features2,
    //                                        const FrameMatch &match,
    //                                        const std::vector<Track> &node_1_tracks,
    //                                        const std::vector<int> &node_1_features_idx);

    // private:
    //     Intrinsics intrinsics_;
    //     PnPSolver pnp_solver_;
    //     Triangulator triangulator_;
    //     ConsistenceTriangulationFilter triangulation_filter_;
    // };

    std::expected<std::unique_ptr<SceneGraph>, VideoReconstructor::Error>
    VideoReconstructor::Reconstruct(const Intrinsics &intrinsics,
                                    const std::vector<FrameData> &frames_data,
                                    const std::vector<FrameMatch> &frames_match)
    {
        if (frames_data.size() < 2 || frames_match.size() < 2 || (frames_match.size() + 1) != frames_data.size())
        {
            std::cout << fmt::format("[VideoReconstructor] FrameData[] size: {}, FrameMatch[] size: {}", frames_data.size(), frames_match.size()) << std::endl;
            return std::unexpected(Error::KImpossibleToInitialize);
        }

        std::unique_ptr<SceneGraph>
            graph = std::make_unique<SceneGraph>(std::make_unique<Atlas>());

        auto first_node_result = first_node_computer_.ComputeNode(intrinsics, frames_data, frames_match);
        if (!first_node_result.has_value())
        {
            return std::unexpected(Error::KImpossibleToInitialize);
        }
        FrameID first_node_frame_id = first_node_result->node.Id();
        const auto &[first_node_pts2d, first_node_descriptors] = FetchImageFeatures(first_node_frame_id, frames_data, first_node_result->inliers_img_features);
        InsertNodeAndGeometry(first_node_result->node,
                              first_node_pts2d,
                              first_node_result->pts3d,
                              first_node_descriptors,
                              first_node_result->inliers_img_features,
                              graph.get());
        LogNodeReprojectionError(intrinsics, graph.get(), first_node_result->node.Id());

        auto second_match_it = std::ranges::find(frames_match, first_node_frame_id, &FrameMatch::query_frame);

        if (second_match_it == frames_match.end())
        {
            return std::move(graph);
        }

        auto fds_from_match = [](const FrameMatch &match, std::span<const FrameData> fds) -> std::pair<size_t, size_t>
        {
            auto it1 = std::ranges::find(fds, match.query_frame, &FrameData::id);
            assert(it1 != frames_data.end());
            auto it2 = std::ranges::find(std::next(it1), fds.end(), match.train_frame, &FrameData::id);
            assert(it2 != frames_data.end());
            return std::make_pair(std::distance(fds.begin(), it1), std::distance(fds.begin(), it2));
        };

        for (const FrameMatch &match : std::ranges::subrange(second_match_it, frames_match.end()))
        {
            auto [frame_idx1, frame_idx2] = fds_from_match(match, std::span<const FrameData>(frames_data));
            const FrameData &fd_1 = frames_data[frame_idx1];
            const FrameData &fd_2 = frames_data[frame_idx2];
            const SceneNode &node_1 = graph->GetNode(fd_1.id);

            std::vector<Track> node_1_tracks;
            node_1_tracks.reserve(node_1.observations.size());

            for (const auto &obs : node_1.observations)
            {
                node_1_tracks.push_back(graph->GetTrack(obs.track_id));
            }

            auto new_node_result = node_sequence_computer_.Next(
                node_1,
                fd_1.frame_features,
                fd_2.frame_features,
                match.features_match,
                node_1_tracks);

            if (!new_node_result)
            {
                std::cout << "[VideoReconstructor] Tracking lost at sequence index: " << frame_idx2 << std::endl;
                break;
            }

            graph->AddNode(new_node_result->node);

            if (new_node_result->new_pts3d.cols() > 0)
            {
                auto next_features = FetchImageFeatures(fd_2.id, frames_data, new_node_result->new_train_indices);
                InsertNodeAndGeometry(new_node_result->node, next_features.first, new_node_result->new_pts3d, next_features.second, graph.get());
            }

            LogNodeReprojectionError(intrinsics, graph.get(), new_node_result->node.Id());
        }

        return {};
    }

}