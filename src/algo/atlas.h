#pragma once

#include <vector>
#include <map>
#include <unordered_map>
#include <span>
#include <Eigen/Dense>

#include "core.h"
#include "algo/scene_graph/scene_node.h"

namespace algo
{
    class Atlas
    {
    public:
        Atlas() = default;

        Track CreateTrack(const Eigen::Vector3d &pt3d, const Descriptor &descriptor);

        void AddNode(const SceneNode &node);
        void AddTrack(const Track &track);
        void AddObservation(FrameID frame_id, const FeatureObservation &obs);

        const Track &GetTrack(TrackID id) const;
        Track &GetTrack(TrackID id);

        const SceneNode &GetNode(FrameID id) const;
        SceneNode &GetNode(FrameID id);

        std::span<const FrameID> GetObservingFrames(TrackID id) const;

        std::span<const Track *const> GetAllTracks() const;
        std::span<const SceneNode *const> GetAllNodes() const;

    private:
        void IndexObservation(FrameID frame_id, TrackID track_id);

        std::map<TrackID, Track> tracks_;
        std::map<FrameID, SceneNode> nodes_;
        std::unordered_map<TrackID, std::vector<FrameID>> track_to_frames_;

        std::vector<const Track *> track_ptrs_;
        std::vector<const SceneNode *> node_ptrs_;

        inline static size_t tracks_counter_{0};
    };
}