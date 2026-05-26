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
        // TODO graph shall not create tracks. Other entity that also holds the same atlas.
        TrackID RegisterTrack(const Eigen::Vector3d &pt3d, const Descriptor &descriptor);
        // TODO remove this.
        void LinkObservationToNode(FrameID node_id, const FeatureObservation &obs);
        void AddCovisibilityEdge(FrameID node_a, FrameID node_b);

        const Track &GetTrack(TrackID id) const;
        std::span<const Track *const> GetAllTracks() const;

        const SceneNode &GetNode(FrameID id) const;
        std::span<const SceneNode *const> GetAllNodes() const;

    private:
        std::unique_ptr<Atlas> atlas_;
    };

    std::vector<TrackID> RegisterTracks(const Eigen::Matrix3Xd &pts3d, const Descriptors &descriptors, SceneGraph *graph_ptr);

    void InsertNodeAndGeometry(const SceneNode &node,
                               const Eigen::Matrix2Xd &pts2d,
                               const Eigen::Matrix3Xd &pts3d,
                               const Descriptors &descriptors,
                               const std::vector<size_t> &features_idx,
                               SceneGraph *graph_ptr);

    void LogNodeReprojectionError(const Intrinsics &intrinsics, SceneGraph *graph, FrameID frame_id);
}