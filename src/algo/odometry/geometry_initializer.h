#pragma once

#include <optional>

#include "algo/core.h"
#include "algo/odometry/pose_guesser.h"
#include "algo/odometry/triangulator.h"
#include "algo/points_from_matches.h"
#include "algo/frames_observation.h"

namespace algo
{
    class GeometryInitializer
    {
    public:
        struct Result
        {
            CameraPose relative_pose;
            Eigen::Matrix3Xd pts_3d;
            std::vector<size_t> inliers_img_features;
        };

        explicit GeometryInitializer(PoseGuesser &pose_guesser) : pose_guesser_(pose_guesser) {};

        std::optional<Result> EstimateRelativeGeometry(const Intrinsics &intrinsics,
                                                       const FramesObsevationMatches &frames_observation);

    private:
        PoseGuesser &pose_guesser_;
    };
}