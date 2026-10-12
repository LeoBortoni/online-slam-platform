#pragma once

#include <Eigen/Core>

namespace algo
{
    struct KeyFrameCriteria
    {
        double min_keyframe_confidence = 0.5;
    };

    bool IsKeyFrame(const Eigen::Matrix2Xd &reference_pts,
                    const Eigen::Matrix2Xd &candidate_pts,
                    KeyFrameCriteria criteria);
}
