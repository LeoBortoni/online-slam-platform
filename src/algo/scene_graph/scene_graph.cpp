#include "algo/scene_graph/scene_graph.h"

#include <vector>

#include "algo/atlas.h"
#include "algo/core.h"
#include "algo/metrics/reproj_error.h"

namespace algo
{
    namespace
    {
        size_t ComputeEdgeWeight(const SceneNode &node_a, const SceneNode &node_b)
        {
            auto get_sorted_tracks = [](const SceneNode &node) -> std::vector<TrackID>
            {
                std::vector<TrackID> node_tracks;
                node_tracks.reserve(node.observations.size());
                for (const auto &obs : node.observations)
                {
                    node_tracks.push_back(obs.track_id);
                }
                std::sort(node_tracks.begin(), node_tracks.end());
                return node_tracks;
            };

            std::vector<TrackID> sorted_tracks_a = get_sorted_tracks(node_a);
            std::vector<TrackID> sorted_tracks_b = get_sorted_tracks(node_b);
            std::vector<TrackID> shared_tracks;

            std::set_intersection(sorted_tracks_a.begin(), sorted_tracks_a.end(), sorted_tracks_b.begin(), sorted_tracks_b.end(), std::back_inserter(shared_tracks));
            size_t weight = shared_tracks.size();
            return weight;
        }
    }

    void SceneGraph::AddNode(const SceneNode &node)
    {
        atlas_->AddNode(node);
    }

    TrackID SceneGraph::RegisterTrack(const Eigen::Vector3d &pt3d, const Descriptor &descriptor)
    {
        Track track = atlas_->CreateTrack(pt3d, descriptor);
        atlas_->AddTrack(track);
        return track.id;
    }
    void SceneGraph::LinkObservationToNode(FrameID node_id, const FeatureObservation &obs)
    {
        // TODO: Some one in future must pass a new descritor that represents the updated track
        atlas_->AddObservation(node_id, obs);
    }

    void SceneGraph::AddCovisibilityEdge(FrameID node_a_id, FrameID node_b_id)
    {
        size_t weight = ComputeEdgeWeight(atlas_->GetNode(node_a_id), atlas_->GetNode(node_b_id));

        SceneNode &node_a = atlas_->GetNode(node_a_id);
        SceneNode &node_b = atlas_->GetNode(node_b_id);
        if (weight > 0)
        {
            node_a.covisible_nodes[node_b_id] = CovisibilityEdge{.target_node = node_b_id, .shared_tracks_count = weight};
            node_b.covisible_nodes[node_a_id] = CovisibilityEdge{.target_node = node_a_id, .shared_tracks_count = weight};
        }
    }

    const Track &SceneGraph::GetTrack(TrackID id) const
    {
        return atlas_->GetTrack(id);
    }

    std::span<const Track *const> SceneGraph::GetAllTracks() const
    {
        return atlas_->GetAllTracks();
    }

    const SceneNode &SceneGraph::GetNode(FrameID id) const
    {
        return atlas_->GetNode(id);
    }

    std::span<const SceneNode *const> SceneGraph::GetAllNodes() const
    {
        return atlas_->GetAllNodes();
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