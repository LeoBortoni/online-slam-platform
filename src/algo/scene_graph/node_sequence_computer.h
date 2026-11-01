#pragma once

#include <optional>
#include <vector>

#include "algo/core.h"
#include "algo/odometry/geometry_initializer.h"
#include "algo/odometry/pnp.h"

namespace algo
{
    class NodeSequenceComputer
    {
    public:
        NodeSequenceComputer(const Intrinsics &intrinsics,
                             PnPSolver &pnp_solver,
                             Triangulator &triangulator,
                             ConsistenceTriangulationFilter &triangulation_filter);

        struct NextResult
        {
            Node node2;
            std::vector<NovelTrack> novel_tracks;
        };

        std::optional<NextResult> Next(const Node &node1,
                                       const Tracks &node1_tracks,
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
    };
}