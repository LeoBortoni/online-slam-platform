#pragma once

#include <vector>
#include <opencv2/opencv.hpp>
#include <optional>

#include "algo/core.h"

namespace algo
{
    class IFeaturesDetector
    {
    public:
        virtual ~IFeaturesDetector() = default;

        virtual std::optional<ImageFeatures> Detect(const cv::Mat &frame) = 0;
    };
}