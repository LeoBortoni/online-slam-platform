#include "algo/odometry/pose_guesser.h"

#include <optional>
#include <iostream>

#include <opencv2/core/eigen.hpp>
#include <Eigen/Core>
#include <fmt/format.h>

#include "algo/core.h"

namespace algo
{
    std::optional<PoseGuesser::Result> PoseGuesser::GuessRelativePose(const Intrinsics &intrinsics,
                                                                      const Eigen::Matrix2Xd &pts1,
                                                                      const Eigen::Matrix2Xd &pts2)
    {
        if (pts1.cols() < 5)
        {
            return std::nullopt;
        }

        cv::Mat k_mat;
        cv::eigen2cv(intrinsics.K, k_mat);

        cv::Mat cv_pts1(pts1.cols(), 1, CV_64FC2, const_cast<double *>(pts1.data()));
        cv::Mat cv_pts2(pts2.cols(), 1, CV_64FC2, const_cast<double *>(pts2.data()));

        cv::Mat inlier_mask;
        cv::Mat E = cv::findEssentialMat(cv_pts1, cv_pts2, k_mat, cv::RANSAC, 0.999, 2.0, inlier_mask);

        if (E.empty())
        {
            std::cout << fmt::format("[PoseGuesser] Empty essential matrix.") << std::endl;
            return std::nullopt;
        }

        cv::Mat R_cv, t_cv;
        int inliers_count = cv::recoverPose(E, cv_pts1, cv_pts2, k_mat, R_cv, t_cv, inlier_mask);

        if (inliers_count == 0)
        {
            std::cout << fmt::format("[PoseGuesser] recoverPose inliers equals 0") << std::endl;
            return std::nullopt;
        }

        CameraPose camera_pose;
        cv::cv2eigen(R_cv, camera_pose.R);
        cv::cv2eigen(t_cv, camera_pose.T);

        std::vector<size_t> inliers_vec;
        inliers_vec.reserve(inlier_mask.rows);
        for (size_t i = 0; i < inlier_mask.rows; ++i)
        {
            if (inlier_mask.at<uint8_t>(i) != 0)
            {
                inliers_vec.push_back(i);
            }
        }

        return Result{std::move(camera_pose), std::move(inliers_vec)};
    }
}