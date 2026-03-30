#pragma once

#include <optional>

#include <opencv2/core/eigen.hpp>
#include <Eigen/Core>

#include "algo/core.h"
#include "algo/odometry/pose_guesser.h"
#include "algo/odometry/triangulator.h"
#include "algo/atlas.h"

namespace algo
{
    class Initializer
    {
    public:
        Initializer(PoseGuesser &pose_guesser, Triangulator &triangulator) : pose_guesser_(pose_guesser),
                                                                             triangulator_(triangulator) {};

        bool InitializeAtlas(Atlas &atlas,
                             const Intrinsics &intrinsics,
                             const FrameData &frame1,
                             const FrameData &frame2,
                             const FrameMatch &matches);

    private:
        PoseGuesser &pose_guesser_;
        Triangulator &triangulator_;
    };

    bool Initializer::InitializeAtlas(Atlas &atlas,
                                      const Intrinsics &intrinsics,
                                      const FrameData &fd1,
                                      const FrameData &fd2,
                                      const FrameMatch &matches)
    {
        return true;
    }

}