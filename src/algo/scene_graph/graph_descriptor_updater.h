#pragma once

#include <vector>

#include "algo/core.h"
#include "algo/scene_graph/scene_graph.h"
#include "algo/scene_graph/scene_node.h"
#include "algo/services/feature_services.h"
#include "algo/services/track_services.h"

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
        GraphDescriptorUpdater(const FeatureServices &feature_services,
                               const IDescriptorComputerStrategy &descriptor_computer,
                               TrackServices &track_services);

        void UpdateNodeDescriptor(SceneGraph *graph, const SceneNode &node);

    private:
        std::vector<Descriptor> GatherDescriptors(const SceneGraph &graph, const Track &track) const;

        const FeatureServices &feature_services_;
        const IDescriptorComputerStrategy &descriptor_computer_;
        TrackServices &track_services_;
    };
}
