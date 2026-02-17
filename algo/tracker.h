#pragma once

#include <vector>
#include <optional>
#include <expected>
#include <ranges>

#include <opencv2/opencv.hpp>

#include "core.h"

namespace algo
{
    enum class TrackerError
    {
        kTooFewDescriptors,
        kFrameMismatch
    };

    struct ChainLink
    {
        CameraPose pose;
        std::vector<Track> tracks;
    };

    ChainLink ComputeInitialChainLink(const Camera &camera, const std::pair<FrameData, FrameData> &frame_pair, const FramePairMatches &matches);

    std::expected<ReconstructionMap, TrackerError> BuildReconstruction(
        const Camera &camera,
        const VideoFrameData &frames,
        const VideoDescriptorsMatches &descriptor_matches);
}