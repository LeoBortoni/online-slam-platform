#pragma once

#include <optional>

#include <Eigen/Core>

#include "algo/core.h"

namespace algo
{

    double ComputeEpipolarError(const CameraPose &relative_pose, const Eigen::Matrix3d &K, const Eigen::Vector2d &pt1, const Eigen::Vector2d &pt2);

    struct MatchesEpipolarError
    {
        double mean;
        double std;
        double max;
        double median;
    };

    MatchesEpipolarError EvaluateMatches(const std::vector<algo::FrameMatch> &matches, const std::vector<algo::FrameData> &frame_data, const std::vector<std::pair<algo::FrameID, algo::CameraPose>> &camera_path, const Eigen::Matrix3d &K);
}