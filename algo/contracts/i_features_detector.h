#pragma once

#include <vector>
#include <opencv2/opencv.hpp>
#include <optional>

#include "core.h"

namespace algo
{
    class IFeaturesDetector
    {
    public:
        virtual ~IFeaturesDetector() = default;

        struct Result
        {
            std::vector<FeaturePoint> feature_pts;
            Descriptors descriptors;
        };

        virtual std::optional<Result> Detect(const cv::Mat &frame) = 0;
    };
}