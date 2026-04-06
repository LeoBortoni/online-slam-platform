#pragma once

#include <optional>

#include <Eigen/Core>

#include "algo/core.h"

namespace algo
{
    class Triangulator
    {
    public:
        Triangulator() = default;
        std::optional<Eigen::Matrix3Xd> GetPts3D(const Intrinsics &intrinsics,
                                                 const CameraPose &pose1,
                                                 const CameraPose &pose2,
                                                 const Eigen::Matrix2Xd &pts1,
                                                 const Eigen::Matrix2Xd &pts2);
    };
}