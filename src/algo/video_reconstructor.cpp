#include "algo/video_reconstructor.h"

#include <expected>

#include "algo/atlas.h"

namespace algo
{

    std::expected<Atlas, VideoReconstructor::Error> VideoReconstructor::Reconstruct(const Intrinsics &intrinsics,
                                                                                    const std::vector<FrameData> &frames_data,
                                                                                    const std::vector<FrameMatch> &frames_match)
    {
        Atlas atlas;

        return atlas;
    }

}