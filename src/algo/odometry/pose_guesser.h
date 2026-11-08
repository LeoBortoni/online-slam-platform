#pragma once

#include <optional>
#include <vector>

#include <Eigen/Core>

#include "algo/camera_pose.h"
#include "algo/core.h"
#include "algo/intrinsics.h"

namespace algo
{
    struct RelativePoseGuess
    {
        CameraPose relative_pose;
        std::vector<size_t> inliners_pts2d;
    };

    // The resulting pose is the rotation matrix from one to the other, and a
    // unitary translation vector. Therefore, this vector is just the direction.
    std::optional<RelativePoseGuess> GuessRelativePose(const Intrinsics &intrinsics,
                                                       const Eigen::Matrix2Xd &pts1,
                                                       const Eigen::Matrix2Xd &pts2);
}
