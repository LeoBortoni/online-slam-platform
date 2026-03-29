#pragma once

#include <vector>
#include <map>
#include <span>
#include <Eigen/Dense>

#include "core.h"

namespace algo
{
    class Atlas
    {
    public:
        Atlas() = default;

        TrackID CreateTrack(const Eigen::Vector3d &pt3d, const Descriptor &descriptor);
        void AddNode(const SceneNode &node);
        void AddObservation(FrameID frame_id, const FeatureObservation &obs);

        const Track &GetTrack(TrackID id) const;
        const SceneNode &GetNode(FrameID id) const;

        std::span<const Track *const> GetAllTracks() const;
        std::span<const SceneNode *const> GetAllNodes() const;

    private:
        std::map<TrackID, Track> tracks_;
        std::map<FrameID, SceneNode> nodes_;

        std::vector<const Track *> track_ptrs_;
        std::vector<const SceneNode *> node_ptrs_;

        size_t tracks_counter_{0};
    };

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

    const SceneNode &Atlas::GetNode(FrameID id) const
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