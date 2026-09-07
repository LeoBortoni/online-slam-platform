#include "algo/services/feature_services.h"

#include <utility>

namespace algo
{
    FrameDescriptors::FrameDescriptors(std::optional<ImageFeatures> features)
        : features_(std::move(features))
    {
    }

    Descriptor FrameDescriptors::At(FeatureIdx index) const
    {
        if (!features_.has_value() || index >= features_->descriptors.size())
        {
            return Descriptor();
        }

        return features_->DescriptorAt(index);
    }

    FeatureServices::FeatureServices(FrameFeaturesRepository *frame_features_repo)
        : frame_features_repo_(frame_features_repo)
    {
    }

    bool FeatureServices::HasFeatures() const
    {
        return frame_features_repo_ != nullptr;
    }

    void FeatureServices::Add(FrameID id, ImageFeatures features)
    {
        if (frame_features_repo_ == nullptr)
        {
            return;
        }

        frame_features_repo_->Add(id, std::move(features));
    }

    std::optional<ImageFeatures> FeatureServices::GetImageFeatures(FrameID id) const
    {
        if (frame_features_repo_ == nullptr)
        {
            return std::nullopt;
        }

        return frame_features_repo_->GetImageFeatures(id);
    }

    FrameDescriptors FeatureServices::DescriptorsOf(FrameID frame_id) const
    {
        return FrameDescriptors(GetImageFeatures(frame_id));
    }
}
