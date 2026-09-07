#pragma once

#include <optional>

#include <Eigen/Core>

#include "algo/core.h"

namespace algo
{
    double ComputeEpipolarError(const CameraPose &relative_pose, const Eigen::Matrix3d &K, const Eigen::Vector2d &pt1, const Eigen::Vector2d &pt2);
}