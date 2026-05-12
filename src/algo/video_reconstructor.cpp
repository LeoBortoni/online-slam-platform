#include "algo/video_reconstructor.h"

#include <expected>
#include <iostream>
#include <ranges>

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
                                   SceneGraph *graph_ptr)
        {
            assert(pts2d.cols() == pts3d.cols() && pts2d.cols() == descriptors.cols());
            graph_ptr->AddNode(node);
            std::vector<TrackID> track_ids = RegisterTracks(pts3d, descriptors, graph_ptr);
            for (size_t i = 0; i < track_ids.size(); i++)
            {
                graph_ptr->LinkObservationToNode(node.Id(), track_ids[i], pts2d.col(i));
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
        auto img_features_pair = FetchImageFeatures(first_node_frame_id, frames_data, first_node_result->inliers_img_features);
        InsertNodeAndGeometry(first_node_result->node, img_features_pair.first, first_node_result->pts3d, img_features_pair.second, graph.get());
        LogNodeReprojectionError(intrinsics, graph.get(), first_node_result->node.Id());

        return {};
    }

}