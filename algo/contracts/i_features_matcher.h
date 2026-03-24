#pragma once

#include <opencv2/opencv.hpp>
#include <optional>

#include "core.h"

namespace algo
{
    class IFeaturesMatcher
    {
    public:
        virtual ~IFeaturesMatcher() = default;
        virtual std::optional<FeatureMatch> GetMatch(const ImageFeatures &if1, const ImageFeatures &if2) = 0;
    };
}