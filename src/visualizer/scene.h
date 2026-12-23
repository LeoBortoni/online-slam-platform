#pragma once

#include <cstddef>
#include <map>
#include <string>
#include <vector>

#include <Eigen/Core>

namespace visualizer
{
    struct CameraIntrinsics
    {
        Eigen::Matrix3f matrix;
        int width;
        int height;
    };

    // Camera-to-world: x_world = axes * x_cam + center.
    struct Camera
    {
        Eigen::Vector3f center;
        Eigen::Matrix3f axes;
    };

    using Cameras = std::map<size_t, Camera>;
    using Points = std::vector<Eigen::Vector3f>;

    struct Status
    {
        std::string name;
        bool is_warning;

        bool operator==(const Status &) const = default;
    };
}
