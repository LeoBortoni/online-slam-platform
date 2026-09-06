#include "algo/atlas.h"

#include <algorithm>
#include <span>

namespace algo
{
    Track Atlas::CreateTrack(const Eigen::Vector3d &pt3d, const Descriptor &descriptor)
    {
        TrackID new_id = tracks_counter_;
        tracks_counter_++;
        return Track{new_id, pt3d, descriptor};
    }

    void Atlas::AddTrack(const Track &track)
    {
        tracks_.insert({track.id, track});
        track_ptrs_.push_back(&tracks_.at(track.id));
    }

    void Atlas::AddNode(const SceneNode &node)
    {
        auto [it, inserted] = nodes_.insert({node.Id(), node});
        if (inserted)
        {
            node_ptrs_.push_back(&it->second);

            for (const FeatureObservation &obs : it->second.GetObservations())
            {
                IndexObservation(node.Id(), obs.track_id);
            }
        }
    }

    void Atlas::IndexObservation(FrameID frame_id, TrackID track_id)
    {
        std::vector<FrameID> &frames = track_to_frames_[track_id];
        if (std::ranges::find(frames, frame_id) == frames.end())
        {
            frames.push_back(frame_id);
        }
    }

    std::span<const FrameID> Atlas::GetObservingFrames(TrackID id) const
    {
        auto it = track_to_frames_.find(id);
        if (it == track_to_frames_.end())
        {
            return {};
        }
        return std::span<const FrameID>(it->second.data(), it->second.size());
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