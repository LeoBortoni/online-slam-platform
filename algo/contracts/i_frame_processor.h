#pragma once

#include <optional>

#include "core.h"
#include "i_features_detector.h"

namespace algo
{
    class IFrameProcessor
    {
    public:
        virtual ~IFrameProcessor() = default;
        virtual std::optional<FrameData> ProcessFrame(const cv::Mat &frame) = 0;
    };
}