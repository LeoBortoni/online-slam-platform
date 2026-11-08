#pragma once

#include <optional>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include "algo/camera_pose.h"
#include "algo/core.h"
#include "algo/intrinsics.h"

namespace algo
{
    struct ConsitenceCriteria
    {
        double max_reproj_err = 3.0;
        double min_depth = 0.05;
    };

    struct Triangulation
    {
        // Only the consistent points
        Eigen::Matrix3Xd pts3d;
        std::vector<size_t> inliners;
    };

    Triangulation
    TriangulatePts(const Intrinsics &intrinsics,
                   const CameraPose &pose1,
                   const CameraPose &pose2,
                   const Eigen::Matrix2Xd &pts1,
                   const Eigen::Matrix2Xd &pts2,
                   ConsitenceCriteria criteria = {});
}