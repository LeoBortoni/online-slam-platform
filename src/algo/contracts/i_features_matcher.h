#pragma once

#include <optional>

#include "core.h"

namespace algo
{
    class IFeaturesMatcher
    {
    public:
        virtual ~IFeaturesMatcher() = default;
        virtual std::vector<FeatureMatch> GetMatch(const ImageFeatures &if1, const ImageFeatures &if2) = 0;
    };
}