#include "reproj_error.h"

#include <optional>
#include <iostream>

#include <Eigen/Core>
#include <Eigen/Geometry>

namespace algo
{
    // std::optional<ReprojErrorResult> ReprojectionError(
    //     const Eigen::Matrix2Xd &pts_2d,
    //     const Eigen::Matrix3Xd &pts_3d,
    //     const Eigen::Matrix<double, 3, 4> &P)
    // {
    //     size_t n_pts = pts_2d.cols();
    //     if (n_pts == 0 || pts_3d.cols() != n_pts)
    //     {
    //         return std::nullopt;
    //     }

    //     Eigen::Matrix3Xd h_projected_pts = P * pts_3d.colwise().homogeneous();
    //     Eigen::Matrix2Xd projected_pts = h_projected_pts.colwise().hnormalized();

    //     Eigen::RowVectorXd distances = (pts_2d - projected_pts).colwise().norm();
    //     // std::cout << distances << std::endl;

    //     double mean = distances.mean();
    //     double std = std::sqrt((distances.array() - mean).square().mean());

    //     return ReprojErrorResult{.mean = mean, .std = std};
    // }

    std::optional<ReprojErrorResult> ReprojectionError(
        const Eigen::Matrix2Xd &pts_2d,
        const Eigen::Matrix3Xd &pts_3d,
        const Eigen::Matrix<double, 3, 4> &P)
    {
        if (pts_2d.cols() == 0 || pts_3d.cols() != pts_2d.cols())
        {
            return std::nullopt;
        }

        Eigen::Matrix3Xd h_projected_pts = P * pts_3d.colwise().homogeneous();

        // --- DEBUGGING BLOCK ---
        Eigen::RowVectorXd depths = h_projected_pts.row(2); // The Z coordinate
        int behind_camera = (depths.array() <= 0.0).count();
        int near_zero = (depths.array().abs() < 1e-3).count();

        if (behind_camera > 0 || near_zero > 0)
        {
            std::cout << "\n[WARNING] Found " << behind_camera << " points physically behind the camera!" << std::endl;
            std::cout << "[WARNING] Found " << near_zero << " points with near-zero depth (division by zero risk)!" << std::endl;
        }
        // -----------------------

        Eigen::Matrix2Xd projected_pts = h_projected_pts.colwise().hnormalized();
        Eigen::RowVectorXd distances = (pts_2d - projected_pts).colwise().norm();

        // --- DEBUGGING BLOCK ---
        double max_err = distances.maxCoeff();
        std::cout << "[DEBUG] The single WORST reprojection error is: " << max_err << " px\n"
                  << std::endl;
        // -----------------------

        double mean = distances.mean();
        double std = std::sqrt((distances.array() - mean).square().mean());

        return ReprojErrorResult{.mean = mean, .std = std};
    }
}