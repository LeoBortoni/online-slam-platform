#include "algo/scene_graph/scene_graph.h"

#include <vector>

#include "algo/atlas.h"
#include "algo/core.h"
#include "algo/metrics/reproj_error.h"

namespace algo
{
    std::vector<CovisibilityEdge> ComputeEdges(const SceneGraph &graph, const SceneNode &node)
    {
        std::unordered_map<FrameID, size_t> shared_counts;

        for (const FeatureObservation &obs : node.GetObservations())
        {
            for (FrameID frame_id : graph.GetObservingFrames(obs.track_id))
            {
                if (frame_id != node.Id())
                {
                    shared_counts[frame_id]++;
                }
            }
        }

        std::vector<CovisibilityEdge> edges;
        edges.reserve(shared_counts.size());

        for (const auto &[frame_id, count] : shared_counts)
        {
            edges.push_back(CovisibilityEdge{.target_node = frame_id, .shared_tracks_count = count});
        }

        return edges;
    }

    void SceneGraph::AddNode(const SceneNode &node)
    {
        atlas_.AddNode(node);
    }

    void SceneGraph::AddObservation(FrameID frame_id, const FeatureObservation &obs)
    {
        atlas_.GetNode(frame_id).AddObservation(obs);
        atlas_.IndexObservation(frame_id, obs.track_id);
    }

    void SceneGraph::AddCovisibilityEdges(FrameID node_id, std::span<const CovisibilityEdge> edges)
    {
        SceneNode &node = atlas_.GetNode(node_id);

        for (const CovisibilityEdge &edge : edges)
        {
            node.covisible_nodes[edge.target_node] = edge;

            SceneNode &target = atlas_.GetNode(edge.target_node);
            target.covisible_nodes[node_id] = CovisibilityEdge{.target_node = node_id, .shared_tracks_count = edge.shared_tracks_count};
        }
    }

    void SceneGraph::UpdateNodePose(FrameID node_id, const CameraPose &pose)
    {
        atlas_.GetNode(node_id).camera_pose = pose;
    }

    const SceneNode &SceneGraph::GetNode(FrameID id) const
    {
        return atlas_.GetNode(id);
    }

    std::span<const FrameID> SceneGraph::GetObservingFrames(TrackID id) const
    {
        return atlas_.GetObservingFrames(id);
    }

    std::span<const SceneNode *const> SceneGraph::GetAllNodes() const
    {
        return atlas_.GetAllNodes();
    }

    std::span<const Track *const> SceneGraph::GetAllTracks() const
    {
        return atlas_.GetAllTracks();
    }
}