#pragma once

#include <optional>

#include <Eigen/Core>

namespace algo
{
    struct ReprojErrorResult
    {
        double mean;
        double std;
    };
    std::optional<ReprojErrorResult> ReprojectionError(const Eigen::Matrix2Xd &pts_2d,
                                                       const Eigen::Matrix3Xd &pts_3d,
                                                       const Eigen::Matrix<double, 3, 4> &P);

    void LogSuspiciousPoints(const Eigen::Matrix2Xd &pts_2d,
                             const Eigen::Matrix3Xd &pts_3d,
                             const Eigen::Matrix<double, 3, 4> &P);
}