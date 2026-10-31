#pragma once

#include <optional>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include "algo/camera_pose.h"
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

    class ConsistenceTriangulationFilter
    {
    public:
        ConsistenceTriangulationFilter(double max_reproj_err = 3.0,
                                       double min_depth = 0.05) : max_reproj_err_(max_reproj_err), min_depth_(min_depth) {}

        std::vector<size_t> GetFilter(const Intrinsics &intrinsics,
                                      const CameraPose &pose1,
                                      const CameraPose &pose2,
                                      const Eigen::Matrix2Xd &pts1,
                                      const Eigen::Matrix2Xd &pts2,
                                      const Eigen::Matrix3Xd &pts3d) const;

    private:
        double max_reproj_err_;
        double min_depth_;
    };
}