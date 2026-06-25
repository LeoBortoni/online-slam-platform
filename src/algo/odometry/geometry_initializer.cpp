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
                                                                                             const FramesObsevation &frames_observation)
    {
        const Eigen::Matrix2Xd &pts1 = frames_observation.pts2d_1;
        const Eigen::Matrix2Xd &pts2 = frames_observation.pts2d_2;
        FrameID id1 = frames_observation.frame1_id;
        FrameID id2 = frames_observation.frame2_id;

        std::cout << fmt::format("[GeometryInitializer] Pts to guess pose: {}", pts1.cols()) << std::endl;

        auto guess_result = pose_guesser_.GuessRelativePose(intrinsics, pts1, pts2);

        if (!guess_result)
        {
            std::cout << fmt::format("[GeometryInitializer] Failed to guess relative pose between frame {} and frame {}", id1, id2) << std::endl;
            return std::nullopt;
        }

        CameraPose relative_pose = std::move(guess_result->relative_pose);
        const std::vector<size_t> &inlier_pts2d = guess_result->inliners_pts2d;

        std::cout << fmt::format("[GeometryInitializer] Guess Relative Pts inliers size {}", inlier_pts2d.size()) << std::endl;

        Eigen::Matrix2Xd filtered_pts1 = pts1(Eigen::all, inlier_pts2d);
        Eigen::Matrix2Xd filtered_pts2 = pts2(Eigen::all, inlier_pts2d);
        CameraPose origin{.R = Eigen::Matrix3d::Identity(), .T = Eigen::Vector3d::Zero()};

        std::optional<Eigen::Matrix3Xd> pts3d_res = triangulator_.GetPts3D(intrinsics, origin, relative_pose, filtered_pts1, filtered_pts2);

        if (!pts3d_res)
        {
            std::cout << fmt::format("[GeometryInitializer] Failed to triangulate pts of frame {} and frame {} with number of pts {}", id1, id2, pts1.cols()) << std::endl;
            return std::nullopt;
        }

        std::vector<size_t> inliers = triangulation_filter_.GetFilter(intrinsics, origin, relative_pose, filtered_pts1, filtered_pts2, pts3d_res.value());

        std::cout << fmt::format("[GeometryInitializer] Passed Triangulation filter: {}/{}", inliers.size(), filtered_pts1.cols()) << std::endl;

        std::vector<size_t> final_inliers;
        final_inliers.reserve(inliers.size());

        for (size_t local_idx : inliers)
        {
            final_inliers.push_back(inlier_pts2d[local_idx]);
        }

        return Result{
            .relative_pose = std::move(relative_pose),
            .pts_3d = pts3d_res.value()(Eigen::all, inliers),
            .inliers_img_features = std::move(final_inliers)};
    }
}