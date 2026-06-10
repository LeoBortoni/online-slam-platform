#include "algo/odometry/geometry_initializer.h"

#include <optional>
#include <iostream>

#include <opencv2/core/eigen.hpp>
#include <Eigen/Core>
#include <fmt/format.h>

#include "algo/core.h"

namespace algo
{
    std::optional<GeometryInitializer::Result> GeometryInitializer::EstimateRelativeGeometry(const Intrinsics &intrinsics,
                                                                                             const FrameData &fd1,
                                                                                             const FrameData &fd2,
                                                                                             const FrameMatch &matches)
    {
        if (fd1.id != matches.query_frame || fd2.id != matches.train_frame)
        {
            std::cout << std::format("[GeometryInitializer] Frames match mismatch: fd1.id {} fd1.id {} query_frame.id {} and train_frame.id {}", fd1.id, fd2.id, matches.query_frame, matches.train_frame) << std::endl;
            return std::nullopt;
        }

        const auto &[pts1, pts2] = Points2DFromMatches(fd1.frame_features.feature_pts, fd2.frame_features.feature_pts, matches.features_match);
        std::cout << fmt::format("[GeometryInitializer] Pts to guess pose: {}", pts1.cols()) << std::endl;
        auto guess_result = pose_guesser_.GuessRelativePose(intrinsics, pts1, pts2);

        if (!guess_result)
        {
            std::cout << std::format("[GeometryInitializer] Failed to guess relative pose between fd1.id {} fd1.id {}", fd1.id, fd2.id) << std::endl;
            return std::nullopt;
        }

        const CameraPose &relative_pose = guess_result->relative_pose;
        const std::vector<size_t> &inlier_pts2d = guess_result->inliners_pts2d;
        std::cout << std::format("[GeometryInitializer] Guess Relative Pts inliers size {}", inlier_pts2d.size()) << std::endl;

        Eigen::Matrix2Xd filtered_pts1 = pts1(Eigen::all, inlier_pts2d);
        Eigen::Matrix2Xd filtered_pts2 = pts2(Eigen::all, inlier_pts2d);
        CameraPose origin{.R = Eigen::Matrix3d::Identity(), .T = Eigen::Vector3d::Zero()};

        std::optional<Eigen::Matrix3Xd> pts3d_res = triangulator_.GetPts3D(intrinsics, origin, relative_pose, filtered_pts1, filtered_pts2);

        if (!pts3d_res)
        {
            std::cout << std::format("[GeometryInitializer] Failed to triangulate pts of fd1.id {} fd1.id {} with number of pts {}", fd1.id, fd2.id, pts1.cols()) << std::endl;
            return std::nullopt;
        }

        std::vector<size_t> inliers = triangulation_filter_.GetFilter(intrinsics, origin, relative_pose, filtered_pts1, filtered_pts2, pts3d_res.value());
        std::cout << std::format("[GeometryInitializer] Passed Triangulation filter: {}/{}", inliers.size(), filtered_pts1.cols()) << std::endl;

        std::vector<size_t> final_inliers;
        final_inliers.reserve(inliers.size());

        for (size_t local_idx : inliers)
        {
            size_t match_idx = inlier_pts2d[local_idx];
            final_inliers.push_back(static_cast<size_t>(matches.features_match[match_idx].feature_train_idx));
        }

        return Result{
            .relative_pose = std::move(relative_pose),
            .pts_3d = pts3d_res.value()(Eigen::all, inliers),
            .inliers_img_features = std::move(final_inliers)};
    }
}