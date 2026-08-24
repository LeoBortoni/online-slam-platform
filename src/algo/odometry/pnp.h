#pragma once

#include <optional>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <opencv2/opencv.hpp>
#include <opencv2/core/eigen.hpp>
#include <fmt/format.h>
#include <glog/logging.h>

#include "algo/core.h"
#include "algo/metrics/reproj_error.h"

namespace algo
{
    class PnPSolver
    {
    public:
        struct Result
        {
            Eigen::Matrix3d R;
            Eigen::Vector3d T;
            std::vector<size_t> inliers;
            double mean_err;
            double std_err;
        };

        PnPSolver() = default;

        std::optional<Result> Solve(const Intrinsics &intrinsics, const Eigen::Matrix2Xd &pts2d, const Eigen::Matrix3Xd &pts3d)
        {
            if (pts3d.cols() < 6)
            {
                return std::nullopt;
            }

            cv::Mat pts3d_cv, pts2d_cv, K;
            cv::eigen2cv(Eigen::MatrixXd(pts3d.transpose()), pts3d_cv);
            cv::eigen2cv(Eigen::MatrixXd(pts2d.transpose()), pts2d_cv);
            cv::eigen2cv(intrinsics.K, K);

            std::vector<int> cv_inliers;
            cv::Mat rvec, tvec;

            LOG(INFO) << fmt::format("Number of points to solve pnp: {}", pts2d.cols());
            // Assuming a 50% rate of outliers, the ransac number of iterations is 72 for 99%.
            bool success = cv::solvePnPRansac(pts3d_cv, pts2d_cv, K, cv::noArray(),
                                              rvec, tvec, false, 2000, 3.0f, 0.99, cv_inliers);

            if (!success || cv_inliers.size() < 6)
            {
                return std::nullopt;
            }

            cv::Mat R_cv;
            cv::Rodrigues(rvec, R_cv);

            Eigen::Matrix3d R;
            Eigen::Vector3d T;
            cv::cv2eigen(R_cv, R);
            cv::cv2eigen(tvec, T);

            Eigen::Matrix<double, 3, 4> extrinsics;
            extrinsics.block<3, 3>(0, 0) = R;
            extrinsics.col(3) = T;
            Eigen::Matrix<double, 3, 4> P = intrinsics.K * extrinsics;

            std::vector<size_t> final_inliers;
            final_inliers.reserve(cv_inliers.size());

            Eigen::Matrix2Xd inlier_pts2d(2, cv_inliers.size());
            Eigen::Matrix3Xd inlier_pts3d(3, cv_inliers.size());

            for (size_t i = 0; i < cv_inliers.size(); ++i)
            {
                size_t idx = static_cast<size_t>(cv_inliers[i]);
                final_inliers.push_back(idx);
                inlier_pts2d.col(i) = pts2d.col(idx);
                inlier_pts3d.col(i) = pts3d.col(idx);
            }

            auto [mean_err, std_err] = ReprojectionError(inlier_pts2d, inlier_pts3d, P).value();

            return Result{R, T, final_inliers, mean_err, std_err};
        }
    };
}