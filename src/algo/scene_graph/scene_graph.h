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
        SceneGraph(Atlas &atlas) : atlas_(atlas) {}

        void RegisterNode(const SceneNode &node);
        TrackID RegisterTrack(const Eigen::Vector3d &pt3d, const Descriptor &descriptor);
        void LinkObservation(FrameID frame_id, TrackID track_id, const Eigen::Vector2d &pt2d);
        void AddCovisibilityEdge(FrameID node_a, FrameID node_b);

    private:
        Atlas &atlas_;
    };
}