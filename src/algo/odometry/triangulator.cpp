#include "algo/odometry/triangulator.h"

#include <optional>

#include <opencv2/core/eigen.hpp>
#include <Eigen/Core>
#include <Eigen/Geometry>

namespace algo
{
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
        P1.leftCols<3>().noalias() = intrinsics.K * pose1.Rwc();
        P1.rightCols<1>().noalias() = intrinsics.K * pose1.Twc();

        Eigen::Matrix<double, 3, 4, Eigen::RowMajor> P2;
        P2.leftCols<3>().noalias() = intrinsics.K * pose2.Rwc();
        P2.rightCols<1>().noalias() = intrinsics.K * pose2.Twc();

        cv::Mat cv_P1(3, 4, CV_64FC1, P1.data());
        cv::Mat cv_P2(3, 4, CV_64FC1, P2.data());

        cv::Mat cv_pts1(1, pts1.cols(), CV_64FC2, const_cast<double *>(pts1.data()));
        cv::Mat cv_pts2(1, pts2.cols(), CV_64FC2, const_cast<double *>(pts2.data()));

        Eigen::Matrix<double, 4, Eigen::Dynamic, Eigen::RowMajor> pts4D(4, pts1.cols());
        cv::Mat cv_pts4D(4, pts1.cols(), CV_64FC1, pts4D.data());

        cv::triangulatePoints(cv_P1, cv_P2, cv_pts1, cv_pts2, cv_pts4D);

        Eigen::Matrix3Xd pts3D = pts4D.colwise().hnormalized();

        return std::move(pts3D);
    }

    std::vector<size_t> ConsistenceTriangulationFilter::GetFilter(const Intrinsics &intrinsics,
                                                                  const CameraPose &pose1,
                                                                  const CameraPose &pose2,
                                                                  const Eigen::Matrix2Xd &pts1,
                                                                  const Eigen::Matrix2Xd &pts2,
                                                                  const Eigen::Matrix3Xd &pts3d) const
    {
        const size_t num_pts = pts3d.cols();
        std::vector<size_t> inliers;
        inliers.reserve(num_pts);

        Eigen::Matrix3Xd pts3d_local_1 = (pose1.Rwc() * pts3d).colwise() + pose1.Twc();
        Eigen::Matrix3Xd pts3d_local_2 = (pose2.Rwc() * pts3d).colwise() + pose2.Twc();

        Eigen::RowVectorXd reproj_err_1 = (pts1 - (intrinsics.K * pts3d_local_1).colwise().hnormalized()).colwise().norm();
        Eigen::RowVectorXd reproj_err_2 = (pts2 - (intrinsics.K * pts3d_local_2).colwise().hnormalized()).colwise().norm();

        for (size_t i = 0; i < num_pts; ++i)
        {
            if (pts3d_local_1.col(i).z() >= min_depth_ && pts3d_local_2.col(i).z() >= min_depth_)
            {
                if (reproj_err_1(i) <= max_reproj_err_ && reproj_err_2(i) <= max_reproj_err_)
                {
                    inliers.push_back(i);
                }
            }
        }

        return inliers;
    }
}