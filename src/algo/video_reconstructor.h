#pragma once

#include <expected>

#include "algo/core.h"
#include "algo/atlas.h"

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

        VideoReconstructor() {}

        std::expected<Atlas, Error> Reconstruct(const Intrinsics &intrinsics,
                                                const std::vector<FrameData> &frames,
                                                const std::vector<FrameMatch> &descriptor_matches);
    };
}