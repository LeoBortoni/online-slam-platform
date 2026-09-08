#pragma once

#include "algo/core.h"
#include "algo/scene_graph/scene_graph.h"
#include "algo/scene_graph/scene_node.h"
#include "algo/scene_graph/node_sequence_computer.h"
#include "algo/scene_graph/graph_descriptor_updater.h"
#include "algo/scene_graph/graph_node_refiner.h"
#include "algo/services/track_services.h"

namespace algo
{
    class GraphSequencer
    {
    public:
        struct SequenceResult
        {
            std::span<const FramesObsevationMatches>::iterator stopped_it;
            bool completed;
        };

        GraphSequencer(const Intrinsics &intrinsics,
                       NodeSequenceComputer &node_sequence_computer,
                       TrackServices &track_services,
                       GraphDescriptorUpdater &descriptor_updater,
                       GraphNodeRefiner &graph_node_refiner,
                       bool local_refinement_enabled)
            : node_sequence_computer_(node_sequence_computer),
              intrinsics_(intrinsics),
              track_services_(track_services),
              descriptor_updater_(descriptor_updater),
              graph_node_refiner_(graph_node_refiner),
              local_refinement_enabled_(local_refinement_enabled) {}

        SequenceResult BuildGraphSequence(std::span<const FramesObsevationMatches> matches, SceneGraph *graph);

    private:
        void ApplyDescriptorUpdate(const SceneGraph &graph, const SceneNode &node);

        const Intrinsics intrinsics_;
        NodeSequenceComputer &node_sequence_computer_;
        TrackServices &track_services_;
        GraphDescriptorUpdater &descriptor_updater_;
        GraphNodeRefiner &graph_node_refiner_;
        bool local_refinement_enabled_;
    };
}