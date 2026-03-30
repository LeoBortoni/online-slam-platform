#pragma once

#include <optional>

#include <opencv2/core/eigen.hpp>
#include <Eigen/Core>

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

    std::optional<Eigen::Matrix3Xd> Triangulator::GetPts3D(const Intrinsics &intrinsics,
                                                           const CameraPose &pose1,
                                                           const CameraPose &pose2,
                                                           const Eigen::Matrix2Xd &pts1,
                                                           const Eigen::Matrix2Xd &pts2)
    {
        if (pts1.cols() < 1 || pts1.cols() != pts2.cols())
        {
            return std::nullopt;
        }

        Eigen::Matrix<double, 3, 4, Eigen::RowMajor> P1;
        P1.leftCols<3>().noalias() = intrinsics.K * pose1.R;
        P1.rightCols<1>().noalias() = intrinsics.K * pose1.T;

        Eigen::Matrix<double, 3, 4, Eigen::RowMajor> P2;
        P2.leftCols<3>().noalias() = intrinsics.K * pose2.R;
        P2.rightCols<1>().noalias() = intrinsics.K * pose2.T;

        cv::Mat cv_P1(3, 4, CV_64FC1, P1.data());
        cv::Mat cv_P2(3, 4, CV_64FC1, P2.data());

        cv::Mat cv_pts1(1, pts1.cols(), CV_64FC2, const_cast<double *>(pts1.data()));
        cv::Mat cv_pts2(1, pts2.cols(), CV_64FC2, const_cast<double *>(pts2.data()));

        Eigen::Matrix<double, 4, Eigen::Dynamic, Eigen::RowMajor> pts4D_d(4, pts1.cols());
        cv::Mat cv_pts4D(4, pts1.cols(), CV_64FC1, pts4D_d.data());

        cv::triangulatePoints(cv_P1, cv_P2, cv_pts1, cv_pts2, cv_pts4D);

        Eigen::Matrix3Xd pts3D = pts4D_d.topRows<3>().array().rowwise() / pts4D_d.row(3).array();

        return std::move(pts3D);
    }
}