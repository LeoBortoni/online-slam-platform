#pragma once

#include <map>

#include "algo/core.h"

namespace algo
{
    class FrameFeaturesRepository
    {
    public:
        void Add(FrameID id, ImageFeatures features);
        std::optional<ImageFeatures> GetImageFeatures(FrameID id) const;

    private:
        std::map<FrameID, ImageFeatures> features_;
    };
}
