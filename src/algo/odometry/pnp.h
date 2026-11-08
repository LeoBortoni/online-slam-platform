#pragma once

#include <optional>
#include <vector>

#include <Eigen/Core>

#include "algo/core.h"
#include "algo/intrinsics.h"

namespace algo
{
    struct PnPSolution
    {
        Eigen::Matrix3d R;
        Eigen::Vector3d T;
        std::vector<size_t> inliers;
        double mean_err;
        double std_err;
    };

    std::optional<PnPSolution> SolvePnP(const Intrinsics &intrinsics,
                                        const Eigen::Matrix2Xd &pts2d,
                                        const Eigen::Matrix3Xd &pts3d);
}
