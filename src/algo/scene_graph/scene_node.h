#pragma once

#include <vector>
#include <map>
#include <span>

#include "algo/camera_pose.h"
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
        FeatureIdx feature_idx;
        Eigen::Vector2d pt2d;
    };

    class SceneNode
    {
    public:
        SceneNode() = delete;
        SceneNode(FrameID id, CameraPose pose) : frame_id_(id),
                                                 camera_pose(pose) {}

        FrameID Id() const { return frame_id_; }

        void AddObservations(std::span<FeatureObservation> observations)
        {
            for (auto &obs : observations)
                observations_.push_back(obs);
        }

        void AddObservation(const FeatureObservation &obs) { observations_.push_back(obs); }

        std::vector<FeatureObservation> &GetObservations() { return observations_; }
        const std::vector<FeatureObservation> &GetObservations() const { return observations_; }

    public:
        CameraPose camera_pose;
        std::map<FrameID, CovisibilityEdge> covisible_nodes;

    private:
        FrameID frame_id_;
        std::vector<FeatureObservation> observations_;
    };
}
