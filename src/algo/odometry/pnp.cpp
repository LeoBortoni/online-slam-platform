#include "algo/odometry/pnp.h"

#include <optional>
#include <vector>

#include <glog/logging.h>
#include <opencv2/opencv.hpp>
#include <opencv2/core/eigen.hpp>
#include <Eigen/Core>
#include <fmt/format.h>

#include "algo/metrics/reproj_error.h"

namespace algo
{
    std::optional<PnPSolution> SolvePnP(const Intrinsics &intrinsics,
                                        const Eigen::Matrix2Xd &pts2d,
                                        const Eigen::Matrix3Xd &pts3d)
    {
        constexpr size_t kMinPoints = 6;
        if (static_cast<size_t>(pts3d.cols()) < kMinPoints)
        {
            LOG(INFO) << fmt::format("PnP rejected: {} 3D-2D pairs, min {}", pts3d.cols(), kMinPoints);
            return std::nullopt;
        }

        cv::Mat pts3d_cv, pts2d_cv, K;
        cv::eigen2cv(Eigen::MatrixXd(pts3d.transpose()), pts3d_cv);
        cv::eigen2cv(Eigen::MatrixXd(pts2d.transpose()), pts2d_cv);
        cv::eigen2cv(intrinsics.K(), K);

        std::vector<int> cv_inliers;
        cv::Mat rvec, tvec;

        LOG(INFO) << fmt::format("Number of points to solve pnp: {}", pts2d.cols());
        // Assuming a 50% rate of outliers, the ransac number of iterations is 72 for 99%.
        bool success = cv::solvePnPRansac(pts3d_cv, pts2d_cv, K, cv::noArray(),
                                          rvec, tvec, false, 2000, 3.0f, 0.99, cv_inliers);

        if (!success || cv_inliers.size() < kMinPoints)
        {
            LOG(INFO) << fmt::format("PnP failed: RANSAC {}, {}/{} inliers, min {}",
                                     success ? "converged" : "did not converge", cv_inliers.size(), pts2d.cols(), kMinPoints);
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
        Eigen::Matrix<double, 3, 4> P = intrinsics.K() * extrinsics;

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

        return PnPSolution{R, T, final_inliers, mean_err, std_err};
    }
}
