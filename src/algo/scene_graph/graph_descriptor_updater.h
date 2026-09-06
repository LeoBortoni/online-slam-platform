#pragma once

#include <vector>

#include "algo/core.h"
#include "algo/scene_graph/scene_graph.h"
#include "algo/scene_graph/scene_node.h"
#include "algo/track/frame_features_repository.h"

namespace algo
{
    class IDescriptorComputerStrategy
    {
    public:
        virtual ~IDescriptorComputerStrategy() = default;
        virtual Descriptor ComputeRepresentative(const std::vector<Descriptor> &descriptors) const = 0;
    };

    class HammingDescriptorComputer : public IDescriptorComputerStrategy
    {
    public:
        HammingDescriptorComputer() = default;
        Descriptor ComputeRepresentative(const std::vector<Descriptor> &descriptors) const override;
    };

    class GraphDescriptorUpdater
    {
    public:
        GraphDescriptorUpdater(const FrameFeaturesRepository *frame_features_repo,
                               const IDescriptorComputerStrategy &descriptor_computer);

        Descriptor UpdateDescriptor(const SceneGraph &graph, const Track &track) const;

    private:
        std::vector<Descriptor> GatherDescriptors(const SceneGraph &graph, const Track &track) const;

        const FrameFeaturesRepository *frame_features_repo_;
        const IDescriptorComputerStrategy &descriptor_computer_;
    };
}
