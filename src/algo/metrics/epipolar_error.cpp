#include "epipolar_error.h"

#include <cmath>
#include <numeric>
#include <algorithm>
#include <ranges>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <Eigen/Dense>

#include "algo/core.h"
namespace algo
{
    double ComputeEpipolarError(const CameraPose &relative_pose, const Eigen::Matrix3d &K, const Eigen::Vector2d &pt1, const Eigen::Vector2d &pt2)
    {
        Eigen::Vector3d t = relative_pose.T;
        Eigen::Matrix3d R = relative_pose.R;

        Eigen::Matrix3d t_x;
        t_x << 0.0, -t.z(), t.y(),
            t.z(), 0.0, -t.x(),
            -t.y(), t.x(), 0.0;

        Eigen::Matrix3d E = t_x * R;

        Eigen::Matrix3d K_inv = K.inverse();
        Eigen::Matrix3d F = K_inv.transpose() * E * K_inv;

        Eigen::Vector3d p1(pt1.x(), pt1.y(), 1.0);
        Eigen::Vector3d p2(pt2.x(), pt2.y(), 1.0);

        Eigen::Vector3d l2 = F * p1;
        Eigen::Vector3d l1 = F.transpose() * p2;

        double d2_den = l2.head<2>().norm();
        double d2 = (d2_den > 1e-8) ? (std::abs(p2.dot(l2)) / d2_den) : 0.0;

        double d1_den = l1.head<2>().norm();
        double d1 = (d1_den > 1e-8) ? (std::abs(p1.dot(l1)) / d1_den) : 0.0;

        return (d1 + d2) / 2.0;
    }
}