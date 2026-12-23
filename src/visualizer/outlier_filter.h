#pragma once

#include <vector>

#include <Eigen/Core>

namespace visualizer
{
    std::vector<Eigen::Vector3f> WithoutFarOutliers(const std::vector<Eigen::Vector3f> &points);
}
