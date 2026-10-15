#include "algo/odometry/keyframe_selector.h"

#include <algorithm>
#include <numbers>
#include <optional>
#include <string>

#include <Eigen/Dense>
#include <fmt/format.h>
#include <glog/logging.h>

namespace algo
{
    namespace
    {
        std::optional<Eigen::Matrix3d> NormalizingTransform(const Eigen::Matrix2Xd &pts)
        {
            const Eigen::Vector2d centroid = pts.rowwise().mean();
            const double mean_distance = (pts.colwise() - centroid).colwise().norm().mean();

            if (mean_distance <= 0.0)
            {
                return std::nullopt;
            }

            const double scale = std::numbers::sqrt2 / mean_distance;
            Eigen::Matrix3d transform;
            transform << scale, 0.0, -scale * centroid.x(),
                0.0, scale, -scale * centroid.y(),
                0.0, 0.0, 1.0;

            return transform;
        }

        std::optional<Eigen::Matrix3d> FitHomography(const Eigen::Matrix2Xd &reference_pts,
                                                     const Eigen::Matrix2Xd &candidate_pts)
        {
            const std::optional<Eigen::Matrix3d> reference_transform = NormalizingTransform(reference_pts);
            const std::optional<Eigen::Matrix3d> candidate_transform = NormalizingTransform(candidate_pts);

            if (!reference_transform || !candidate_transform)
            {
                return std::nullopt;
            }

            const Eigen::Matrix2Xd reference = (*reference_transform * reference_pts.colwise().homogeneous()).topRows<2>();
            const Eigen::Matrix2Xd candidate = (*candidate_transform * candidate_pts.colwise().homogeneous()).topRows<2>();

            Eigen::MatrixXd design(2 * reference.cols(), 9);

            for (Eigen::Index i = 0; i < reference.cols(); ++i)
            {
                const double x = reference(0, i);
                const double y = reference(1, i);
                const double u = candidate(0, i);
                const double v = candidate(1, i);

                design.row(2 * i) << x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y, -u;
                design.row(2 * i + 1) << 0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y, -v;
            }

            const Eigen::JacobiSVD<Eigen::MatrixXd> svd(design, Eigen::ComputeFullV);
            const Eigen::Matrix<double, 9, 1> nullspace = svd.matrixV().col(8);
            const Eigen::Matrix3d normalized_homography =
                Eigen::Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>>(nullspace.data());

            return candidate_transform->inverse() * normalized_homography * *reference_transform;
        }

        std::optional<double> HomographyErrorPx(const Eigen::Matrix2Xd &reference_pts,
                                                const Eigen::Matrix2Xd &candidate_pts)
        {
            const Eigen::Index total = reference_pts.cols();

            if (total != candidate_pts.cols())
            {
                LOG(ERROR) << fmt::format("Keyframe selector: {} reference points but {} candidate points",
                                          total, candidate_pts.cols());
                return std::nullopt;
            }

            constexpr Eigen::Index kMinPointsForHomography = 4;
            if (total < kMinPointsForHomography)
            {
                return std::nullopt;
            }

            const std::optional<Eigen::Matrix3d> homography = FitHomography(reference_pts, candidate_pts);

            if (!homography)
            {
                return std::nullopt;
            }

            const Eigen::Matrix2Xd predicted = (*homography * reference_pts.colwise().homogeneous()).colwise().hnormalized();
            Eigen::VectorXd residuals = (candidate_pts - predicted).colwise().norm().transpose();

            auto middle = residuals.begin() + residuals.size() / 2;
            std::nth_element(residuals.begin(), middle, residuals.end());

            return *middle;
        }
    }

    bool IsKeyFrame(const Eigen::Matrix2Xd &reference_pts,
                    const Eigen::Matrix2Xd &candidate_pts,
                    KeyFrameCriteria criteria)
    {
        const std::optional<double> error_px = HomographyErrorPx(reference_pts, candidate_pts);
        const bool is_keyframe = error_px.has_value() && *error_px >= criteria.min_homography_error_px;

        LOG(INFO) << fmt::format("Keyframe homography error {} px (min {:.2f} px) over {} correspondences -> {}",
                                 error_px ? fmt::format("{:.2f}", *error_px) : std::string("n/a"),
                                 criteria.min_homography_error_px, candidate_pts.cols(),
                                 is_keyframe ? "keyframe" : "skip");

        return is_keyframe;
    }
}
