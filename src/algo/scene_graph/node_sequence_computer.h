#pragma once

#include <optional>
#include <vector>

#include "algo/core.h"
#include "algo/scene_graph/scene_graph.h"
#include "algo/scene_graph/scene_node.h"
#include "algo/odometry/geometry_initializer.h"
#include "algo/odometry/pnp.h"
#include "algo/track/frame_features_repository.h"
#include "algo/track/track_repository.h"

namespace algo
{
    class NodeSequenceComputer
    {
    public:
        NodeSequenceComputer(const Intrinsics &intrinsics,
                             PnPSolver &pnp_solver,
                             Triangulator &triangulator,
                             ConsistenceTriangulationFilter &triangulation_filter,
                             TrackRepository &track_repo,
                             const FrameFeaturesRepository *frame_features_repo);

        struct NextResult
        {
            SceneNode node2;
            std::vector<FeatureObservation> node1_new_observations;
        };

        std::optional<NextResult> Next(const SceneNode &node1,
                                       const FramesObsevationMatches &obs);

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
            std::vector<size_t> inlier_indices;
            Eigen::Matrix3Xd novel_pts3d;
        };

        TriangulationResult TriangulateNovelFeatures(
            const CameraPose &pose_node1,
            const CameraPose &pose_node2,
            const Eigen::Matrix2Xd &unknown_pts1,
            const Eigen::Matrix2Xd &unknown_pts2) const;

    private:
        const Intrinsics intrinsics_;
        PnPSolver &pnp_solver_;
        Triangulator &triangulator_;
        ConsistenceTriangulationFilter &triangulation_filter_;
        TrackRepository &track_repo_;
        const FrameFeaturesRepository *frame_features_repo_;
    };
}