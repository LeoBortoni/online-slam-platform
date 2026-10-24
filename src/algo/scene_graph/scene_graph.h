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
        void AddCovisibilityEdges(FrameID node_id, std::span<const CovisibilityEdge> edges);
        void UpdateNodePose(FrameID node_id, const CameraPose &pose);

        const SceneNode &GetNode(FrameID id) const;
        std::span<const FrameID> GetObservingFrames(TrackID id) const;
        std::span<const SceneNode *const> GetAllNodes() const;
        std::span<const Track *const> GetAllTracks() const;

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

    std::vector<CovisibilityEdge> ComputeEdges(const SceneGraph &graph, const SceneNode &node);
}