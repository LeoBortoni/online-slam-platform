#pragma once

#include <vector>
#include <map>

#include "algo/core.h"

namespace algo
{
    struct CovisibilityEdge
    {
        FrameID target_node;
        size_t shared_tracks_count;
    };

    struct FeatureObservation
    {
        FrameID frame_id;
        TrackID track_id;
        size_t frame_feature_idx;
        Eigen::Vector2d pt2d;
    };

    class SceneNode
    {
    public:
        SceneNode() = delete;
        SceneNode(FrameID id, const CameraPose &pose) : frame_id_(id), camera_pose(pose) {}

        FrameID Id() const { return frame_id_; }

    public:
        CameraPose camera_pose;
        std::vector<FeatureObservation> observations;
        std::map<FrameID, CovisibilityEdge> covisible_nodes;

    private:
        FrameID frame_id_;
    };
}
