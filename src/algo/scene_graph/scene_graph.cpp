#include "algo/scene_graph/scene_graph.h"

#include <vector>

#include "algo/atlas.h"

namespace algo
{
    void SceneGraph::RegisterNode(const SceneNode &node)
    {
        atlas_.AddNode(node);
    }

    TrackID SceneGraph::RegisterTrack(const Eigen::Vector3d &pt3d, const Descriptor &descriptor)
    {
        return atlas_.CreateTrack(pt3d, descriptor);
    }

    void SceneGraph::LinkObservation(FrameID frame_id, TrackID track_id, const Eigen::Vector2d &pt2d)
    {
        FeatureObservation obs;
        obs.track_id = track_id;
        obs.pt2d = pt2d;
        atlas_.AddObservation(frame_id, obs);
    }

    void SceneGraph::AddCovisibilityEdge(FrameID node_a, FrameID node_b)
    {
        SceneNode &node_a_obj = atlas_.GetNode(node_a);
        SceneNode &node_b_obj = atlas_.GetNode(node_b);

        std::vector<TrackID> tracks_a;
        tracks_a.reserve(node_a_obj.observations.size());
        for (const auto &obs : node_a_obj.observations)
        {
            tracks_a.push_back(obs.track_id);
        }
        std::sort(tracks_a.begin(), tracks_a.end());

        std::vector<TrackID> tracks_b;
        tracks_b.reserve(node_b_obj.observations.size());
        for (const auto &obs : node_b_obj.observations)
        {
            tracks_b.push_back(obs.track_id);
        }
        std::sort(tracks_b.begin(), tracks_b.end());

        std::vector<TrackID> shared_tracks;
        std::set_intersection(tracks_a.begin(), tracks_a.end(), tracks_b.begin(), tracks_b.end(), std::back_inserter(shared_tracks));

        size_t weight = shared_tracks.size();

        if (weight > 0)
        {
            node_a_obj.covisible_nodes[node_b] = CovisibilityEdge{.target_node = node_b, .shared_tracks_count = weight};
            node_b_obj.covisible_nodes[node_a] = CovisibilityEdge{.target_node = node_a, .shared_tracks_count = weight};
        }
    }
}