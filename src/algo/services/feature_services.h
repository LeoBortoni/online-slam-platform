#pragma once

#include <optional>

#include "algo/core.h"
#include "algo/frames_observation.h"
#include "algo/scene_graph/scene_node.h"
#include "algo/repositories/frame_features_repository.h"

namespace algo
{
    class FrameDescriptors
    {
    public:
        FrameDescriptors() = default;
        explicit FrameDescriptors(std::optional<ImageFeatures> features);

        Descriptor At(FeatureIdx index) const;

    private:
        std::optional<ImageFeatures> features_;
    };

    class FeatureServices
    {
    public:
        FeatureServices(FrameFeaturesRepository *frame_features_repo);

        bool HasFeatures() const;

        void Add(FrameID id, ImageFeatures features);
        std::optional<ImageFeatures> GetImageFeatures(FrameID id) const;
        FrameDescriptors DescriptorsOf(FrameID frame_id) const;

    private:
        FrameFeaturesRepository *frame_features_repo_;
    };
}
