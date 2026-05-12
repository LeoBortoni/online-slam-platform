#pragma once

#include <vector>
#include <Eigen/Dense>

#include "algo/core.h"
#include "algo/atlas.h"

namespace algo
{
    class SceneGraph
    {
    public:
        SceneGraph(std::unique_ptr<Atlas> atlas) : atlas_(std::move(atlas)) {}

        void AddNode(const SceneNode &node);
        TrackID RegisterTrack(const Eigen::Vector3d &pt3d, const Descriptor &descriptor);
        void LinkObservationToNode(FrameID node_id, TrackID track_id, const Eigen::Vector2d &pt2d);
        void AddCovisibilityEdge(FrameID node_a, FrameID node_b);

        const Track &GetTrack(TrackID id) const;
        Track &GetTrack(TrackID id);

        const SceneNode &GetNode(FrameID id) const;
        SceneNode &GetNode(FrameID id);

    private:
        std::unique_ptr<Atlas> atlas_;
    };
}