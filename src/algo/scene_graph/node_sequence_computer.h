#pragma once

#include <optional>

#include "algo/core.h"
#include "algo/scene_graph/scene_graph.h"
#include "algo/scene_graph/scene_node.h"
#include "algo/odometry/geometry_initializer.h"
#include "algo/odometry/pnp.h"

namespace algo
{
    class NodeSequenceComputer
    {
    public:
        struct Result
        {
            SceneNode node;
            std::vector<FeatureObservation> tracked_observations;
            std::vector<FeatureIdx> features_indexes;
            Eigen::Matrix3Xd pts3d;
        };

        NodeSequenceComputer(const Intrinsics &intrinsics,
                             PnPSolver &pnp_solver,
                             Triangulator &triangulator,
                             ConsistenceTriangulationFilter &triangulation_filter);

        std::optional<Result> Next(const SceneNode &node1,
                                   const ImageFeatures &img_features1,
                                   const ImageFeatures &img_features2,
                                   const FrameMatch &match,
                                   const std::vector<Track> &node_1_tracks) const;

    private:
        struct CameraPoseResult
        {
            CameraPose pose;
            std::vector<size_t> inliers;
        };

        std::optional<CameraPoseResult> ComputeCameraPose(
            const Eigen::Matrix2Xd &known_pts2d,
            const Eigen::Matrix3Xd &known_pts3d) const;

        struct TriangulationResult
        {
            std::vector<FeatureIdx> features_2_idxs;
            Eigen::Matrix3Xd novel_pts3d;
        };

        TriangulationResult TriangulateNovelFeatures(
            const SceneNode &node1,
            const SceneNode &new_node,
            const ImageFeatures &img_features1,
            const ImageFeatures &img_features2,
            const std::vector<FeatureMatch> &unknown_matches) const;

    private:
        const Intrinsics intrinsics_;
        PnPSolver &pnp_solver_;
        Triangulator &triangulator_;
        ConsistenceTriangulationFilter &triangulation_filter_;
    };
}