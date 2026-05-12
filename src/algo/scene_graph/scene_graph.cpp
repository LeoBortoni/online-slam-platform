#include "algo/scene_graph/scene_graph.h"

#include <vector>

#include "algo/atlas.h"
#include "algo/core.h"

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
    void SceneGraph::LinkObservationToNode(FrameID node_id, TrackID track_id, const Eigen::Vector2d &pt2d)
    {
        // TODO: Some one in future must pass a new descritor that represents the updated track
        FeatureObservation obs;
        obs.track_id = track_id;
        obs.pt2d = pt2d;
        obs.frame_id = node_id;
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

    Track &SceneGraph::GetTrack(TrackID id)
    {
        return atlas_->GetTrack(id);
    }

    const SceneNode &SceneGraph::GetNode(FrameID id) const
    {
        return atlas_->GetNode(id);
    }

    SceneNode &SceneGraph::GetNode(FrameID id)
    {
        return atlas_->GetNode(id);
    }
}