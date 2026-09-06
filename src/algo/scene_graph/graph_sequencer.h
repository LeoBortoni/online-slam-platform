#pragma once

#include "algo/core.h"
#include "algo/scene_graph/scene_graph.h"
#include "algo/scene_graph/scene_node.h"
#include "algo/scene_graph/node_sequence_computer.h"
#include "algo/scene_graph/graph_descriptor_updater.h"
#include "algo/track/track_repository.h"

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
                       TrackRepository &track_repo,
                       GraphDescriptorUpdater &descriptor_updater)
            : node_sequence_computer_(node_sequence_computer),
              intrinsics_(intrinsics),
              track_repo_(track_repo),
              descriptor_updater_(descriptor_updater) {}

        SequenceResult BuildGraphSequence(std::span<const FramesObsevationMatches> matches, SceneGraph *graph);

    private:
        void ApplyDescriptorUpdate(const SceneGraph &graph, const SceneNode &node);

        const Intrinsics intrinsics_;
        NodeSequenceComputer &node_sequence_computer_;
        TrackRepository &track_repo_;
        GraphDescriptorUpdater &descriptor_updater_;
    };
}