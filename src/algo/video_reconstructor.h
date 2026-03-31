#pragma once

#include <expected>

#include "algo/core.h"
#include "algo/atlas.h"
#include "algo/odometry/epipolar_estimator.h"

namespace algo
{
    class VideoReconstructor
    {
    public:
        enum class Error
        {
            kLostTrack,
            kInternal
        };

        VideoReconstructor(EpipolarEstimator &epipolar_estimator) : epipolar_estimator_(epipolar_estimator) {}

        std::expected<Atlas, Error> Reconstruct(const Intrinsics &intrinsics,
                                                const std::vector<FrameData> &frames,
                                                const std::vector<FrameMatch> &descriptor_matches);

    private:
        EpipolarEstimator &epipolar_estimator_;
    };
}