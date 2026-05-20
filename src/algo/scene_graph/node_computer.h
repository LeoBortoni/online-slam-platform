#pragma once

#include <optional>

#include "algo/core.h"
#include "algo/scene_graph/scene_graph.h"
#include "algo/scene_graph/scene_node.h"
#include "algo/odometry/geometry_initializer.h"

namespace algo
{
    class FirstNodeComputer
    {
    public:
        struct Result
        {
            SceneNode node;
            Eigen::Matrix3Xd pts3d;
            std::vector<size_t> inliers_img_features;
        };

        FirstNodeComputer(GeometryInitializer &geometry_initializer) : geometry_initializer_(geometry_initializer) {}

        std::optional<Result> ComputeNode(const Intrinsics &intrinsics,
                                          const std::vector<FrameData> &frames_data,
                                          const std::vector<FrameMatch> &descriptor_matches);

    private:
        GeometryInitializer &geometry_initializer_;
    };

    class NodeSequenceComputer
    {
    public:
        struct SequenceResult
        {
            SceneNode node;
            std::vector<std::pair<TrackID, size_t>> tracked_inliers;
            std::vector<size_t> features_indexes;
            Eigen::Matrix3Xd pts3d;
        };
        NodeSequenceComputer(const Intrinsics &intrinsics,
                             //  const PnPSolver &pnp_solver,
                             const Triangulator &triangulator,
                             const ConsistenceTriangulationFilter &triangulation_filter) : intrinsics_(intrinsics), triangulator_(triangulator), triangulation_filter_(triangulation_filter) {};

        std::optional<SequenceResult> Next(const SceneNode &node1,
                                           const ImageFeatures &img_features1,
                                           const ImageFeatures &img_features2,
                                           const FrameMatch &match,
                                           const std::vector<Track> &node_1_tracks) { return std::nullopt; }

    private:
        const Intrinsics intrinsics_;
        // PnPSolver pnp_solver_;
        const Triangulator &triangulator_;
        const ConsistenceTriangulationFilter &triangulation_filter_;
    };
}