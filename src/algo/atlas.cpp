#include "algo/atlas.h"

#include <span>

namespace algo
{
    TrackID Atlas::CreateTrack(const Eigen::Vector3d &pt3d, const Descriptor &descriptor)
    {
        TrackID new_id = tracks_counter_;
        tracks_.insert({new_id, Track{new_id, pt3d, descriptor}});
        track_ptrs_.push_back(&tracks_.at(new_id));
        tracks_counter_++;
        return new_id;
    }

    void Atlas::AddNode(const SceneNode &node)
    {
        auto [it, inserted] = nodes_.insert({node.frame_id, node});
        if (inserted)
        {
            node_ptrs_.push_back(&it->second);
        }
    }

    void Atlas::AddObservation(FrameID frame_id, const FeatureObservation &obs)
    {
        nodes_.at(frame_id).observations.push_back(obs);
    }

    const Track &Atlas::GetTrack(TrackID id) const
    {
        return tracks_.at(id);
    }

    Track &Atlas::GetTrack(TrackID id)
    {
        return tracks_.at(id);
    }

    const SceneNode &Atlas::GetNode(FrameID id) const
    {
        return nodes_.at(id);
    }

    SceneNode &Atlas::GetNode(FrameID id)
    {
        return nodes_.at(id);
    }

    std::span<const Track *const> Atlas::GetAllTracks() const
    {
        return std::span<const Track *const>(track_ptrs_.data(), track_ptrs_.size());
    }

    std::span<const SceneNode *const> Atlas::GetAllNodes() const
    {
        return std::span<const SceneNode *const>(node_ptrs_.data(), node_ptrs_.size());
    }

}