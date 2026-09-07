#include "algo/repositories/frame_features_repository.h"

#include <utility>

namespace algo
{
    void FrameFeaturesRepository::Add(FrameID id, ImageFeatures features)
    {
        features_.insert_or_assign(id, std::move(features));
    }

    std::optional<ImageFeatures> FrameFeaturesRepository::GetImageFeatures(FrameID id) const
    {
        auto it = features_.find(id);
        if (it == features_.end())
        {
            return std::nullopt;
        }
        return it->second;
    }
}
