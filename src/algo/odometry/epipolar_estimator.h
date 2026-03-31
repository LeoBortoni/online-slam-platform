#pragma once

#include <optional>
#include <iostream>

#include <opencv2/core/eigen.hpp>
#include <Eigen/Core>
#include <fmt/format.h>

#include "algo/core.h"
#include "algo/odometry/pose_guesser.h"
#include "algo/odometry/triangulator.h"
#include "algo/atlas.h"
#include "algo/points_from_matches.h"

namespace algo
{
    class EpipolarEstimator
    {
    public:
        struct EpipolarGeometry
        {
            CameraPose relative_pose;
            Eigen::Matrix3Xd pts_3d;
            Eigen::Matrix2Xd pts1_2d;
            Eigen::Matrix2Xd pts2_2d;
        };

        EpipolarEstimator(PoseGuesser &pose_guesser, Triangulator &triangulator) : pose_guesser_(pose_guesser),
                                                                                   triangulator_(triangulator) {};

        std::optional<EpipolarGeometry> EstimateRelativeGeometry(const Intrinsics &intrinsics,
                                                                 const FrameData &frame1,
                                                                 const FrameData &frame2,
                                                                 const FrameMatch &matches);

    private:
        PoseGuesser &pose_guesser_;
        Triangulator &triangulator_;
    };

    inline std::optional<EpipolarEstimator::EpipolarGeometry> EpipolarEstimator::EstimateRelativeGeometry(const Intrinsics &intrinsics,
                                                                                                          const FrameData &fd1,
                                                                                                          const FrameData &fd2,
                                                                                                          const FrameMatch &matches)
    {
        if (fd1.id != matches.query_frame || fd2.id != matches.train_frame)
        {
            std::cout << std::format("[Initializer] Frames match mismatch: fd1.id {} fd1.id {} query_frame.id {} and train_frame.id {}", fd1.id, fd2.id, matches.query_frame, matches.train_frame) << std::endl;
            return std::nullopt;
        }

        const auto &[pts1, pts2] = Points2DFromMatches(fd1.frame_features.feature_pts, fd2.frame_features.feature_pts, matches.features_match);
        auto guess_result = pose_guesser_.GuessRelativePose(intrinsics, pts1, pts2);

        if (!guess_result)
        {
            std::cout << std::format("[Initializer] Failed to guess relative pose between fd1.id {} fd1.id {}", fd1.id, fd2.id) << std::endl;
            return std::nullopt;
        }

        const CameraPose &relative_pose = guess_result->relative_pose;
        const std::vector<size_t> &inlier_pts2d = guess_result->inliners_pts2d;
        Eigen::Matrix2Xd filtered_pts1 = pts1(Eigen::all, inlier_pts2d);
        Eigen::Matrix2Xd filtered_pts2 = pts2(Eigen::all, inlier_pts2d);
        CameraPose origin{.R = Eigen::Matrix3d::Identity(), .T = Eigen::Vector3d::Zero()};

        std::optional<Eigen::Matrix3Xd> pts3d_res = triangulator_.GetPts3D(intrinsics, origin, relative_pose, filtered_pts1, filtered_pts2);

        if (!pts3d_res)
        {
            std::cout << std::format("[Initializer] Failed to triangulate pts of fd1.id {} fd1.id {} with number of pts {}", fd1.id, fd2.id, pts1.cols()) << std::endl;
            return std::nullopt;
        }

        return EpipolarGeometry{.relative_pose = std::move(relative_pose),
                                .pts_3d = std::move(*pts3d_res),
                                .pts1_2d = std::move(filtered_pts1),
                                .pts2_2d = std::move(filtered_pts1)};
    }
}