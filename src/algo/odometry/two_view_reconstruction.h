#pragma once

#include <optional>
#include <vector>

#include "algo/core.h"
#include "algo/intrinsics.h"
#include "algo/frames_observation.h"

namespace algo
{
    struct TwoViewReconstruction
    {
        CameraPose relative_pose;
        Eigen::Matrix3Xd pts3d;
        std::vector<size_t> inlier_matches;
    };

    std::optional<TwoViewReconstruction> ReconstructTwoViews(const Intrinsics &intrinsics,
                                                             const Eigen::Matrix2Xd &pts2d_1,
                                                             const Eigen::Matrix2Xd &pts2d_2);
}
