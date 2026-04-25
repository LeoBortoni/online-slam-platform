#pragma once

#include <optional>

#include "algo/core.h"
#include "algo/odometry/pose_guesser.h"
#include "algo/odometry/triangulator.h"
#include "algo/atlas.h"
#include "algo/points_from_matches.h"

namespace algo
{
    class GeometryInitializer
    {
    public:
        struct Result
        {
            CameraPose relative_pose;
            Eigen::Matrix3Xd pts_3d;
            Eigen::Matrix2Xd pts1_2d;
            Eigen::Matrix2Xd pts2_2d;
            Descriptors descriptors;
        };

        GeometryInitializer(PoseGuesser &pose_guesser,
                            Triangulator &triangulator,
                            ConsistenceTriangulationFilter &triangulation_filter) : pose_guesser_(pose_guesser),
                                                                                    triangulator_(triangulator),
                                                                                    triangulation_filter_(triangulation_filter) {};

        std::optional<Result> EstimateRelativeGeometry(const Intrinsics &intrinsics,
                                                       const FrameData &frame1,
                                                       const FrameData &frame2,
                                                       const FrameMatch &matches);

    private:
        PoseGuesser &pose_guesser_;
        Triangulator &triangulator_;
        ConsistenceTriangulationFilter &triangulation_filter_;
    };
}