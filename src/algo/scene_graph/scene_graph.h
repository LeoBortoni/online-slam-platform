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

        void AddNode(const SceneNode &node);
        void AddObservation(FrameID frame_id, const FeatureObservation &obs);
        void AddCovisibilityEdge(FrameID node_a, FrameID node_b);

        const SceneNode &GetNode(FrameID id) const;
        std::span<const FrameID> GetObservingFrames(TrackID id) const;
        std::span<const SceneNode *const> GetAllNodes() const;

    private:
        Atlas &atlas_;
    };

    class SceneGraphFactory
    {
    public:
        SceneGraphFactory(Atlas *atlas) : atlas_(atlas) {}
        std::unique_ptr<SceneGraph> Create() { return std::make_unique<SceneGraph>(*atlas_); }

    private:
        Atlas *atlas_;
    };
}